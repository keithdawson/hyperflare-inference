# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Export CUDA graph resources with explicit allocation-relative bindings."""

from __future__ import annotations

import ctypes as C
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
import os
import json
from pathlib import Path
import weakref


@dataclass(frozen=True)
class Reference:
    allocation: str
    offset: int = 0


@dataclass(frozen=True)
class Relocation:
    offset: int
    target: Reference
    kind: str = "pointer"


@dataclass(frozen=True)
class Argument:
    """Parameter bytes and explicit bindings needed when allocations relocate."""

    size: int
    relocations: tuple[Relocation, ...] = ()
    numeric: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class FileSource:
    """Immutable tensor bytes appended directly from a checkpoint file."""

    path: Path
    offset: int
    nbytes: int

    def __post_init__(self):
        from .checkpoint_source import source_size

        if self.offset < 0 or self.nbytes <= 0 or self.offset + self.nbytes > source_size(self.path):
            raise ValueError("tensor source must name a nonempty range within its checkpoint file")


@dataclass(frozen=True)
class Allocation:
    name: str
    address: int
    nbytes: int
    alignment: int = 256
    initialize: str = "snapshot"
    relocations: tuple[Relocation, ...] = ()
    preserve_address: bool = False
    memory: str = "device"
    snapshot_spans: tuple[tuple[int, int], ...] | None = None
    sizing: dict | None = None


@dataclass(frozen=True)
class Kernel:
    function: int
    module: str
    arguments: tuple[Argument, ...]


class _Cuda:
    def __init__(self):
        self.lib = C.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt" else C.CDLL("libcuda.so.1")

    def call(self, name, *args):
        function = getattr(self.lib, name)
        function.restype = C.c_int
        status = function(*args)
        self.check(name, status)

    def check(self, name, status):
        if status:
            message = C.c_char_p()
            self.lib.cuGetErrorString(C.c_int(status), C.byref(message))
            raise RuntimeError(f"{name}: CUDA {status}: {message.value!r}")


@lru_cache(maxsize=1)
def _cuda_driver() -> _Cuda:
    return _Cuda()



class RuntimeCore:
    """Metadata adapter retaining captured graph and allocation owners during native export."""

    def __init__(self, *, allocations, modules, kernels, owners=(), reservations=(),
                 events=None, transports=(), device_address_floor=0, recorder=None):
        self.allocations = tuple(allocations)
        self.modules, self.kernels = modules, tuple(kernels)
        self.owners, self.reservations = tuple(owners), tuple(reservations)
        self.events, self.transports = dict(events or {}), tuple(transports)
        self.device_address_floor = device_address_floor
        self.recorder = recorder
        self.export_counts = dict(kernels=len(self.kernels), modules=len(self.modules),
            cubin_bytes=sum(len(image) for image in self.modules.values() if isinstance(image, bytes)))

    def write(self, path, graphs, *, execution=None, server=None, progress=None, core_data=None,
              publisher=None, sources=False, rebuild_weights=None, zero_ranges=()):
        import flare_heliopause
        from .core_snapshot import _OPTIONS
        from .rebuild_manifest import rebuild_weights_metadata, weight_payload_request

        if any(isinstance(module, bytes) for module in self.modules.values()):
            raise ValueError("module images must be native recorder handles or cubin file paths")
        context, _ = flare_heliopause.current_context()
        from . import provenance
        provenance.flush_finalizers()
        # Absent cache configuration stays absent: the native exporter owns
        # default destination and cache selection.
        cache = _OPTIONS.get()
        request = dict(path=str(path), context=context, graphs=_graphs(graphs, recorder=self.recorder),
            allocations=[asdict(a) for a in self.allocations], kernels=[asdict(k) for k in self.kernels],
            modules={name: str(path) for name,path in self.modules.items()},
            roots=[a.name for a in self.allocations],
            cupti_path=_cupti_path(), publisher=_publisher_metadata(publisher),
            reservations=[(r["address"], r["nbytes"]) for r in self.reservations], events=self.events,
            transports=self.transports, device_address_floor=self.device_address_floor, execution=execution,
            server=server, core_data=None if core_data is None else core_data.export_metadata(),
            rebuild_weights=None if rebuild_weights is None else rebuild_weights_metadata(rebuild_weights),
            weight_payload=weight_payload_request(rebuild_weights),
            zero_ranges=list(zero_ranges), sources=sources,
            options=_cache_options(cache))
        self.source_path = Path(path)
        self._capture(request, (self, self.owners, graphs), self.recorder)

    def _capture(self, request, owners, recorder):
        import flare_heliopause

        self.native_output = flare_heliopause.export_capture(json.dumps(request), owners, recorder)
        output = json.loads(self.native_output.summary())
        self.allocations = tuple(Allocation(**a) for a in output["allocations"])
        self.module_globals = output["module_globals"]
        self.external = output["external"]
        self.export_counts = output["export_counts"]


@dataclass
class _RecordedGraphMetadata:
    recorder: object
    executable: int = 0

    def release(self, executable):
        try:
            self.recorder.release_graph(executable)
        finally:
            if self.executable == executable:
                self.executable = 0

    def record(self, graph):
        if self.executable:
            self.release(self.executable)
        executable = int(graph.raw_cuda_graph_exec())
        try:
            self.recorder.record_graph(int(graph.raw_cuda_graph()), executable)
            graph.register_destroy_callback(partial(self.release, executable))
        except BaseException as error:
            try:
                self.release(executable)
            except BaseException as cleanup:
                error.add_note(f"graph metadata cleanup failed: {cleanup!r}")
            raise
        self.executable = executable


class RecordedExportGraph:
    """Own immutable native graph metadata and its externally retained CUDA pools."""

    def __init__(self, recorder, recorded, context, pools, owners=()):
        self.recorder, self.recorded, self.context = recorder, recorded, context
        self.pools = tuple(pools)
        self.owners = tuple(owners)
        self._release = weakref.finalize(self, recorder.release_template, recorded)

    def reset(self):
        self._release()
        self.recorded = 0
        self.pools = ()
        self.owners = ()


CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH = 1
CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY = 8
PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS = (
    CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
    | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
)


def _executable_instantiation_flags(graph) -> int:
    """Read the CUDA instantiation bitmask recorded on a live ``CUgraphExec`` handle."""
    executable = int(graph.raw_cuda_graph_exec())
    flags = C.c_uint64(0)
    _cuda_driver().call("cuGraphExecGetFlags", C.c_void_p(executable), C.byref(flags))
    return int(flags.value)


def record_export_graph(
    graph,
    storage,
    *,
    owners=(),
    instantiation_flags=CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
):
    """Retain a captured template, its executable and external export resources.

    Owners must not reference the graph: Torch's destruction finalizer retains
    them independently. Native replay callers must drain before resetting graphs.
    When ``instantiation_flags`` is an integer bitmask, the graph must retain a
    live CUDA template without post-instantiation release metadata; export
    combines ``instantiation_flags`` with any permitted flags already present on
    the instantiated executable so Helios instantiates the graph with matching
    flags while honoring per-node stream priorities. Passing ``None`` clears any
    prior ``_flare_instantiation_flags`` override so export reads flags from the
    live executable or recorded metadata.
    """
    if instantiation_flags is not None:
        if (
            type(instantiation_flags) is not int
            or instantiation_flags < 0
            or instantiation_flags & ~PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS
        ):
            raise ValueError("graph instantiation flags may only select automatic free and node priority")
        if getattr(graph, "_flare_graph_metadata", None) is not None:
            raise ValueError("graph instantiation flags require a retained CUDA graph template")
        try:
            template = int(graph.raw_cuda_graph())
        except RuntimeError as error:
            raise ValueError("graph instantiation flags require a retained CUDA graph template") from error
        if not template:
            raise ValueError("graph instantiation flags require a retained CUDA graph template")
    pools = (storage.pool, storage.graph_pool)
    owned = {pool.id for pool in pools}
    if not set(graph.pools()) <= owned:
        raise ValueError("export graph uses a CUDA pool without an external owner")
    # Device pointers in captured nodes do not retain their Python resource owners.
    # Release these references only when the graph is reset or collected.
    graph.retain_object((pools, tuple(owners)), synchronize_before_release=True)
    instantiate_graph(graph)
    if hasattr(graph, "_flare_instantiation_flags"):
        delattr(graph, "_flare_instantiation_flags")
    if instantiation_flags is not None:
        prior_flags = _executable_instantiation_flags(graph)
        if (
            type(prior_flags) is not int
            or prior_flags < 0
            or prior_flags & ~PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS
        ):
            raise ValueError("captured graph executable carries unsupported CUDA instantiation flags")
        graph._flare_instantiation_flags = prior_flags | instantiation_flags
    return graph


def capture_graph(*, retain_graphs=False):
    """Copy export metadata before releasing a graph's CUDA template."""
    import torch
    from .module_images import ModuleImages

    if not retain_graphs:
        return torch.cuda.CUDAGraph()
    images = ModuleImages.current()
    if images is None:
        return torch.cuda.CUDAGraph(keep_graph=True)
    graph = torch.cuda.CUDAGraph(keep_graph=False)
    metadata = _RecordedGraphMetadata(images.native)
    graph._flare_graph_metadata = metadata
    graph.register_post_instantiate_hook(metadata.record)
    return graph


def instantiate_graph(graph):
    """Instantiate retained templates or validate recorded export executables."""
    metadata = getattr(graph, "_flare_graph_metadata", None)
    if metadata is None:
        graph.instantiate()
    elif not metadata.executable or metadata.executable != int(graph.raw_cuda_graph_exec()):
        raise RuntimeError("export graph metadata does not match its instantiated executable")


def _graphs(graphs, *, recorder=None):
    result = []
    for name, graph in graphs.items():
        if isinstance(graph, RecordedExportGraph):
            if graph.recorder is not recorder:
                raise ValueError(f"graph {name!r} metadata belongs to another native module recorder")
            if not graph.recorded:
                raise ValueError(f"graph {name!r} export metadata has been released")
            result.append(dict(name=name, recorded=graph.recorded))
            continue
        flags = getattr(graph, "_flare_instantiation_flags", None)
        if flags is not None:
            if type(flags) is not int or flags < 0 or flags & ~PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS:
                raise ValueError("graph instantiation flags may only select automatic free and node priority")
            template = int(graph.raw_cuda_graph())
            if not template:
                raise ValueError("graph instantiation flags require a retained CUDA graph template")
            result.append(dict(name=name, graph=template, instantiate_flags=flags))
            continue
        executable = int(graph.raw_cuda_graph_exec())
        metadata = getattr(graph, "_flare_graph_metadata", None)
        template = (0 if metadata is not None and metadata.executable and metadata.executable == executable
                    else int(graph.raw_cuda_graph()))
        result.append(dict(name=name, graph=template, executable=executable))
    return result


def _cache_options(cache, options=None):
    reuse = None if cache is None else cache.reuse_weights
    if reuse is not None:
        reuse = dict(
            reuse,
            preparation_manifest=None if options is None else options.get('preparation_manifest'),
            rebuild_manifest=None if options is None else options.get('rebuild_manifest'),
        )
    return dict(cache=None if cache is None else str(cache.cache), no_weights=False if cache is None else cache.no_weights,
                remote_cache=False if cache is None else cache.remote_cache,
                reuse_weights=reuse)


def _cupti_path():
    from .module_images import cupti_library
    return str(cupti_library())


def _publisher_metadata(publisher):
    return None if publisher is None else publisher.native_request


def export_model(prepared, images, storage, path, *, options, progress=None, publisher=None, bundle_only=False,
                 sources=False):
    """Hand captured handles and preparation metadata to the native exporter."""
    import flare_heliopause
    from .tensor_metadata import live_metadata
    from .core_snapshot import _OPTIONS
    from .rebuild_manifest import rebuild_weights_metadata, weight_payload_request
    from .memory_inventory import collect_inventory, print_inventory

    if storage.error is not None:
        raise RuntimeError("native core allocator failed") from storage.error
    if prepared._consumed:
        raise RuntimeError("runtime core export requires an unused prepared model")
    context, _ = flare_heliopause.current_context()
    flare_heliopause.export_synchronize(context, (prepared, storage, images))
    dynamic = tuple(storage.dynamic_regions)
    elastic = tuple(getattr(storage, "elastic_regions", ()))
    zero_ranges = [(address, size) for address, size in prepared.export_zero_ranges
        if not any(region.address <= address < region.address + region.extent for region in dynamic)]
    zero_ranges.extend((segment["address"], segment["total_size"])
                       for segment in storage.graph_pool.snapshot(include_traces=False))
    inactive = storage.unused_ranges()
    zero_ranges.extend((start, end - start) for start, end in inactive)
    transports = [runtime.native_description() for runtime in storage.transports]
    for runtime in storage.transports:
        runtime.close()
    for transport in transports:
        zero_ranges.extend((transport[part]["address"], transport[part]["nbytes"])
                           for part in ("region", "counters"))
    zero_ranges.extend((region.address, region.nbytes) for region in elastic if region.nbytes)
    allocations = [Allocation(f"device-{index}", mapping.address, mapping.nbytes,
        alignment=storage.granularity, preserve_address=True)
        for index, mapping in enumerate(sorted(storage.mappings.values(), key=lambda m: m.address))]
    imports = {} if storage.peer_storage is None else storage.peer_storage.imported
    allocations.extend(Allocation(f"peer-{index}", address, size, alignment=storage.granularity,
        initialize="zero", preserve_address=True, memory="peer")
        for index, (address, size) in enumerate(sorted(imports.items())))
    _NAMED_HOST_REGIONS = ("ergo_cpu_moe_mailbox", "ergo_cpu_moe_hot_masks")
    allocations.extend(
        Allocation(
            region.name if getattr(region, "name", None) in _NAMED_HOST_REGIONS else f"host-{index}",
            region.address,
            region.extent,
            alignment=(2 << 20) if getattr(region, "name", None) == "ergo_cpu_moe_mailbox" else 4096,
            preserve_address=True,
            memory="mapped_host",
        )
        for index, region in enumerate(storage.host_regions)
        if not region.closed
    )
    allocations.extend(Allocation(region.name, region.address, region.extent, alignment=storage.granularity,
        initialize="zero", preserve_address=True, sizing=dict(capacity=region.group,
        unit_bytes=region.unit_bytes, maximum=region.maximum)) for region in dynamic)
    allocations.extend(Allocation(region.name, region.address, region.nbytes, alignment=storage.granularity,
        initialize="zero", preserve_address=True) for region in elastic)
    numeric_bounds = [*allocations, *(Allocation(f"recorded-{address}", address, size)
        for address, (size, kind) in images.allocations.items() if kind == "device")]
    numeric, parameter_layouts = live_metadata(
        numeric_bounds, storage.numeric_storage, prepared.buffers, zero_ranges=zero_ranges)
    # Warmup/binding has finalized expert storage by export time.
    from . import provenance
    provenance.flush_finalizers()
    context, _ = flare_heliopause.current_context()
    # Absent cache configuration stays absent; the native exporter decides.
    cache = _OPTIONS.get()
    extra_modules = {}
    server = None if bundle_only else {**prepared.server_config, **options}
    model_contract = prepared.server_config.get("model_contract")
    has_codec_layout = (
        isinstance(model_contract, dict)
        and isinstance(model_contract.get("cache"), dict)
        and bool(model_contract["cache"].get("codec_layout"))
    )
    if has_codec_layout:
        from .kv_codec import GPU_CODEC_MODULE_NAME, compile_gpu_codec_cubin

        cubin_path = compile_gpu_codec_cubin(
            device=storage.device,
            cache_dir=None if cache is None else cache.kernel_cache,
        )
        extra_modules[GPU_CODEC_MODULE_NAME] = str(cubin_path)
        if server is not None:
            contract_copy = dict(server["model_contract"])
            cache_copy = dict(contract_copy["cache"])
            layout_copy = dict(cache_copy["codec_layout"])
            layout_copy["gpu_module"] = GPU_CODEC_MODULE_NAME
            cache_copy["codec_layout"] = layout_copy
            contract_copy["cache"] = cache_copy
            server = {**server, "model_contract": contract_copy}
    request = dict(path=str(path), context=context, rank=storage.rank, granularity=storage.granularity,
        world_size=storage.world, local_ranks=storage.local_ranks,
        publisher=_publisher_metadata(publisher),
        peer_addresses=[] if storage.peer_storage is None else list(storage.peer_storage.owned),
        peer_mappings=[] if storage.peer_storage is None else
            [part for parts in storage.peer_storage.imported_mappings.values() for part in parts],
        graphs=_graphs(prepared.graphs, recorder=images.native), allocations=[asdict(a) for a in allocations], discover_allocations=True,
        modules=extra_modules,
        events=prepared.export_events, numeric=numeric, inactive=inactive,
        parameter_layouts=parameter_layouts, zero_ranges=zero_ranges, transports=transports,
        device_address_floor=storage.EXTERNAL_FLOOR if storage.integrated else 0,
        execution=prepared.export_manifest(), server=server,
        core_data=None if bundle_only or prepared.core_data is None else prepared.core_data.export_metadata(),
        rebuild_weights=None if getattr(prepared, "rebuild_weights", None) is None else
            rebuild_weights_metadata(prepared.rebuild_weights),
        weight_payload=weight_payload_request(getattr(prepared, "rebuild_weights", None)),
        options=_cache_options(cache, options), sources=sources)
    core = RuntimeCore(allocations=allocations, modules={}, kernels=(), owners=(prepared, storage, images))
    core.source_path = Path(path)
    core._capture(request, core.owners, images.native)
    core.memory_inventory = collect_inventory(prepared, storage, core, external=core.external)
    if publisher is not None:
        print_inventory([core.memory_inventory], console=getattr(progress, "console", None))
    return core
