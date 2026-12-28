"""Opt-in, frozen-weight forces for the AlphaNet ML-IAP edge wrapper."""

import torch

from alphanet.models.alphanet import _fused_ops, scatter
from alphanet.models.moment import has_moments, torch_moment
from alphanet.models.phase import envelope, smooth_floor, weight_sum


def configure(model, mode="partial", tile=0):
    """Call once on a fresh wrapper after moving weights to the final device."""
    if getattr(model, "apply_zbl", False):
        raise ValueError("Use native ML-IAP for an explicit ZBL correction")
    mode, *flags = mode.split("+")
    if getattr(model, "cinf", False):
        # Replace polynomial descriptors and interpolation with the
        # original SiLU MLPs. Preserve split GEMMs and halo scheduling.
        if any(
            f.startswith(
                ("stash", "res16", "center66", "delta60", "slope63", "guard30", "rows67", "emit54")
            )
            for f in flags
        ):
            raise ValueError(
                "cinf requires continuous descriptors and full-precision activation caches"
            )
        flags = [
            f
            for f in flags
            if f not in {"emb0", "emb1", "emb2", "emb3", "local210", "local211", "local212", "local213"}
            and not (f[:-1] in {"poly", "cuda", "warp"} and f[-1] in "34567")
        ]
    chunks = [f for f in flags if f.startswith("chunk75")]
    if chunks:
        from alphanet.infer._accelerated.workspace import SIZES

        required = {
            "chain241",
            "pair59c",
            "sched45",
            "scale50",
            "front1",
            "back180",
            "joint",
            "gate",
            "seg",
            "trans",
            "lut",
            "jac",
            "pack",
            "core42",
            "gemm_peaks",
        }
        if (
            mode != "fp3"
            or tile
            or len(chunks) != 1
            or chunks[0][7:] not in SIZES
            or not required.issubset(flags)
            or not {"emit54b", "emit54c", "emit54d"}.intersection(flags)
            or any(
                f.startswith(
                    (
                        "tape34b",
                        "delta60a",
                        "delta60c",
                        "save51",
                        "gate38",
                        "center66",
                        "rows67",
                        "panel73",
                        "adj71",
                        "stash",
                        "res16",
                    )
                )
                for f in flags
            )
            or not any(f.startswith("narrow_") for f in flags)
        ):
            raise ValueError(
                "Use chunk75a-g on direct packed pair59c domains with sched45 and emit54b-d"
            )
        model._chunk75 = SIZES[chunks[0][7:]]
        for layer in model.message_layers:
            layer._chunk75 = model._chunk75
        flags.remove(chunks[0])
    paired = [t for t in flags if t.startswith("pack78")]
    if paired:
        from alphanet.infer._accelerated.workspace import PACK78

        if len(paired) != 1 or paired[0][6:] not in PACK78 or not chunks:
            raise ValueError("Use one pack78a-g variant with chunk75")
        for layer in model.message_layers:
            layer._pack78 = paired[0][6:]
        flags.remove(paired[0])
    if "core42" in flags:
        if tile or "joint" not in flags:
            raise ValueError("Use core42 on direct shrinking domains with joint messages")
        flags.remove("core42")
        model._core42 = True
    rows67 = [f for f in flags if f.startswith("rows67")]
    if rows67:
        from alphanet.infer._accelerated.sorted_receivers import SCHEDULES

        if (
            len(rows67) != 1
            or rows67[0][6:] not in SCHEDULES
            or tile
            or not {"emb0", "front1", "back180", "joint", "gate", "seg", "trans", "lut"}.issubset(flags)
            or any(f.startswith(("save51", "delta60", "res16", "stash")) for f in flags)
        ):
            raise ValueError("Use one rows67 schedule on a direct emb0/front1/back180 cone")
        model._rows67 = SCHEDULES[rows67[0][6:]]
        flags.remove(rows67[0])
        for layer in model.message_layers:
            layer._rows67 = True
            layer.diagonal[0].weight._rows67 = True
    center66 = [f for f in flags if f.startswith("center66")]
    if center66:
        if (
            len(center66) != 1
            or mode != "fp3"
            or tile
            or not {"chain241", "lut", "pack", "jac", "gemm_peaks"}.issubset(flags)
            or any(
                f.startswith(
                    (
                        "emit54",
                        "slope63",
                        "tape34b",
                        "pair59",
                        "pack35",
                        "sum62",
                        "split43",
                        "res16",
                        "stash",
                    )
                )
                for f in flags
            )
        ):
            raise ValueError("Use an experimental center66 pair with chain241, jac, pack and lut")
        flags.remove(center66[0])
    emit54 = [f for f in flags if f.startswith("emit54")]
    if emit54:
        if (
            len(emit54) != 1
            or "chain241" not in flags
            or not any(f.startswith("local21") for f in flags)
        ):
            raise ValueError("Use one emit54 mode with chain241 and local21")
        flags.remove(emit54[0])
    slope63 = "slope63" in flags
    if slope63:
        if not {"chain241", "jac", "sched45", "lut"}.issubset(flags) or any(
            f.startswith(("tape34", "save51", "res16", "stash")) for f in flags
        ):
            raise ValueError("Use slope63 with chain241, sched45 and jac, optionally delta60")
        flags.remove("slope63")
    delta60 = [f for f in flags if f in ("delta60a", "delta60b", "delta60c")]
    if delta60:
        if (
            len(delta60) != 1
            or not {"front1", "back180", "jac", "lut"}.issubset(flags)
            or not any(f in ("chain240", "chain241") for f in flags)
            or any(f.startswith(("save51", "res16", "stash")) for f in flags)
        ):
            raise ValueError("Use one delta60 mode with chain24, front1, back180, jac and lut")
        flags.remove(delta60[0])
    save51 = [f for f in flags if f in ("save51a", "save51b")]
    if save51:
        if (
            len(save51) != 1
            or not any(f.startswith("front") for f in flags)
            or not any(f.startswith("back18") for f in flags)
            or not ("chain240" in flags or "chain241" in flags)
        ):
            raise ValueError("Use save51a or save51b with chain24, front and back18")
        flags.remove(save51[0])
    if "scale50" in flags:
        if (
            not any(f in ("chain240", "chain241") for f in flags)
            or not any(f in ("back180", "back181", "back182", "back183") for f in flags)
            or any(f.startswith(("split43",)) for f in flags)
        ):
            raise ValueError("Use scale50 with a chained projection and back18")
        model._scale50 = True
        flags.remove("scale50")
    panel73 = [f for f in flags if f.startswith("panel73")]
    if panel73:
        from alphanet.infer._accelerated.panels import OPTIONS

        if (
            len(panel73) != 1
            or panel73[0][7:] not in OPTIONS
            or not {"chain241", "pair59c", "sched45"}.issubset(flags)
            or any(f.startswith(("sum62", "sum68", "center66", "adj71")) for f in flags)
            or slope63
            or "tape34b" in flags
        ):
            raise ValueError(
                "Choose a panel73 variant with pair59c, chain241, sched45 and FP32 or tape34a"
            )
        for layer in model.message_layers:
            layer.dir_proj._panel73 = panel73[0][7:]
        flags.remove(panel73[0])
    adj71 = [f for f in flags if f.startswith("adj71")]
    if adj71:
        from alphanet.infer._accelerated.angular_vjp import parse

        if (
            len(adj71) != 1
            or not ({"pair59b", "pair59c"} & set(flags))
            or any(f.startswith(("sum62", "sum68", "center66")) for f in flags)
        ):
            raise ValueError("Use adj71 with inherited backward scales and standard summation")
        method, layers = parse(adj71[0])
        for i, layer in enumerate(model.message_layers):
            if str(i) in layers:
                layer.dir_proj._adj71 = method
        flags.remove(adj71[0])
    summation = [f for f in flags if f.startswith(("sum62", "sum68"))]
    if summation:
        from alphanet.infer._accelerated.chained_projection import REDUCTIONS

        if (
            len(summation) != 1
            or summation[0] not in REDUCTIONS
            or not any(f in ("chain240", "chain241") for f in flags)
            or any(f.startswith(("pack35", "split43")) for f in flags)
        ):
            raise ValueError("Choose one sum62 or sum68 schedule with a chained directional projection")
        flags.remove(summation[0])
    inherited = [f for f in flags if f in ("pair59a", "pair59b", "pair59c")]
    if inherited:
        if (
            len(inherited) != 1
            or not any(f in ("chain240", "chain241") for f in flags)
            or any(f.startswith(("pack35", "split43")) for f in flags)
        ):
            raise ValueError("Use pair59 with chain240 or chain241 and the frozen AlphaNet weights")
        flags.remove(inherited[0])
    schedule45 = "sched45" in flags
    if schedule45:
        if not ("chain240" in flags or "chain241" in flags) or any(
            x.startswith(("pack35", "split43")) for x in flags
        ):
            raise ValueError("Use sched45 with chain240 or chain241")
        flags.remove("sched45")
    split43 = [x for x in flags if x.startswith("split43")]
    if split43:
        if (
            len(split43) != 1
            or "chain240" not in flags
            or any(x.startswith(("pack35", "tape34")) for x in flags)
        ):
            raise ValueError("Use split43 with chain240 and full FP32 cached activations")
        flags.remove(split43[0])
    nodes32 = [x for x in flags if x.startswith("node32")]
    if nodes32:
        if len(nodes32) != 1 or mode != "fp3":
            raise ValueError("Choose a single fp3+node32 schedule")
        flags.remove(nodes32[0])
    guard = "guard30" in flags
    if guard:
        if tile or not {"joint", "gate"}.issubset(flags) or mode not in ("fp3", "phase"):
            raise ValueError("Guarded FP64 replay requires direct gpu8 with joint+gate")
        flags.remove("guard30")
    chain = [x for x in flags if x in ("chain240", "chain241")]
    pack35 = [x for x in flags if x in ("pack35a", "pack35b", "pack35c")]
    if pack35:
        if len(pack35) != 1 or not chain:
            raise ValueError("Choose one pack35 option with chained projections")
        flags.remove(pack35[0])
    tape = [x for x in flags if x in ("tape34a", "tape34b")]
    if tape:
        if len(tape) != 1 or not chain:
            raise ValueError("Choose one experimental tape34 codec with chain240 or chain241")
        flags.remove(tape[0])
    if chain:
        if (
            len(chain) != 1
            or tile
            or not {"pack", "gemm_peaks", "joint", "lut"}.issubset(flags)
            or any(x.startswith(("stash", "res16")) for x in flags)
        ):
            raise ValueError("Choose one chain24 option with pack+gemm_peaks+joint+lut")
        flags.remove(chain[0])
    local = [x for x in flags if x in ("local210", "local211", "local212", "local213")]
    if local:
        if (
            len(local) != 1
            or not set(("pack", "lut", "jac")).issubset(flags)
            or not set(flags) & {"cuda4", "cuda5"}
        ):
            raise ValueError("Choose one fused local descriptor with pack+lut+jac+cuda4 or cuda5")
        flags.remove(local[0])
    residual = [x for x in flags if x in ("res16z", "res16d", "res16zd")]
    if residual:
        if (
            len(residual) != 1
            or not {"gemm_peaks", "lut", "joint", "trans", "jac"}.issubset(flags)
            or not any(f.startswith("front") for f in flags)
            or tile
            or any(f.startswith(("stash", "back18", "narrow")) for f in flags)
        ):
            raise ValueError("Choose one res16 option with gemm_peaks+lut+jac+joint+trans+front1")
        flags.remove(residual[0])
    narrow = [x for x in flags if x.startswith("narrow_")]
    auto_gate = [
        x for x in flags if x in ("gate380", "gate381", "gate382", "gate383", "gate384", "gate385")
    ]
    if auto_gate:
        if (
            len(auto_gate) != 1
            or not narrow
            or not set(flags).intersection(("front0", "front1", "front2", "front3"))
        ):
            raise ValueError("Choose one gate38 option with narrow and front")
        flags.remove(auto_gate[0])
    if narrow:
        if (
            len(narrow) != 1
            or "joint" not in flags
            or mode != "fp3"
            or any(x.startswith("stash") for x in flags)
        ):
            raise ValueError("Select one narrow schedule with fp3+joint and no stash")
        flags.remove(narrow[0])
    back = [x for x in flags if x in ("back180", "back181", "back182", "back183")]
    if back:
        if len(back) != 1 or "trans" not in flags:
            raise ValueError("Choose one back18 variant with trans")
        flags.remove(back[0])
    subset = [x for x in flags if x in ("storej", "storez", "stored", "storezd", "storejz", "storejd")]
    if subset:
        if len(subset) != 1 or "stash16" not in flags:
            raise ValueError("Select one cache subset for stash16")
        flags.remove(subset[0])
    packed = [x for x in flags if x in ("stash0", "stash16", "stash24")]
    if packed:
        if (
            len(packed) != 1
            or not set(("joint", "lut", "jac")).issubset(flags)
            or mode != "fp3"
            or tile
            or set(flags) & {"stream", "graph", "buffer"}
        ):
            raise ValueError("Select one stash variant for direct fp3+lut+jac+joint")
        flags.remove(packed[0])
    emb = [x for x in flags if x in ("emb0", "emb1", "emb2", "emb3")]
    if emb:
        if len(emb) != 1 or "lut" not in flags or tile or set(flags) & {"stream", "graph", "buffer"}:
            raise ValueError("Choose one embedding kernel for a direct LUT domain")
        flags.remove(emb[0])
    front = [x for x in flags if x in ("front0", "front1", "front2", "front3")]
    if front:
        if len(front) > 1 or "trans" not in flags:
            raise ValueError("Choose one front kernel with trans")
        flags.remove(front[0])
    transpose = "trans" in flags
    if transpose:
        if "joint" not in flags:
            raise ValueError("trans requires joint")
        flags.remove("trans")
    backend = [x for x in flags if x.startswith(("blas_", "gemm_"))]
    if backend:
        if len(backend) != 1 or mode != "fp3":
            raise ValueError("Use only one projection backend with fp3")
        flags.remove(backend[0])
    polynomial = [x for x in flags if x[:-1] in ("poly", "cuda", "warp") and x[-1] in "34567"]
    if polynomial:
        if len(polynomial) != 1 or "jac" not in flags or mode != "fp3":
            raise ValueError("Choose one polynomial with fp3+jac")
        if polynomial[0][:4] != "poly" and set(flags) & {"graph", "buffer"}:
            raise ValueError("Use an uncaptured stream for a CUDA polynomial")
        flags.remove(polynomial[0])
    if set(flags) - {
        "graph",
        "stream",
        "rank",
        "gate",
        "jac",
        "buffer",
        "lut",
        "seg",
        "joint",
        "tune",
        "nodes",
        "pack",
    } or len(flags) != len(set(flags)):
        raise ValueError("Unsupported or duplicate ML-IAP option")
    if ("lut" in flags or "tune" in flags) and "rank" not in flags:
        raise ValueError("lut and tune require fp3+rank")
    if "joint" in flags and "gate" not in flags:
        raise ValueError("joint requires gate")
    if "pack" in flags and "rank" not in flags:
        raise ValueError("pack requires rank")
    if "seg" in flags and mode not in ("phase", "fp3"):
        raise ValueError("seg requires phase or fp3")
    if "buffer" in flags and ("graph" in flags or tile or mode not in ("phase", "fp3")):
        raise ValueError("Use buffer instead of graph for untiled phase/fp3")
    capture = "graph" in flags or "buffer" in flags
    model._buffer = "buffer" in flags
    model._graph_hits = 0
    stream = "stream" in flags
    if ("rank" in flags and mode != "fp3") or (
        set(flags) & {"gate", "jac"} and mode not in ("phase", "fp3")
    ):
        raise ValueError("Use fp3 for rank, fp3 or phase for gate/jac")
    if stream and (capture or tile <= 0 or mode not in ("phase", "split", "bf3", "fp3")):
        raise ValueError("Streaming requires phase/split/bf3/fp3, a positive tile and no capture")
    if mode not in ("fused", "partial", "folded", "phase", "split", "bf3", "fp3") or tile < 0:
        raise ValueError("Unsupported ML-IAP mode or negative tile size")
    if getattr(model, "_fast_mode", None):
        raise ValueError("Use a fresh wrapper when changing backends")
    if not model.a.is_cuda or model.a.dtype != torch.float32 or _fused_ops is None:
        raise RuntimeError("Fast ML-IAP requires CUDA FP32 and importable AlphaNet Triton ops")
    if model.last_layer.out_features != 1 or model.last_layer_quantum.out_features != 1:
        raise ValueError("ML-IAP requires a single site energy")
    if any(layer.reduce_mode != "sum" for layer in model.message_layers):
        raise ValueError("Fast ML-IAP currently requires sum aggregation")
    model.eval().requires_grad_(False)
    if guard:
        from alphanet.infer._accelerated.refine import install

        install(model)
    model._node_recompute = "nodes" in flags
    model._pack_features = "pack" in flags
    if chain:
        model._chain24 = int(chain[0][-1])
    if emb:
        model._emb16 = int(emb[0][-1])
    for k, layer in enumerate(model.message_layers):
        layer._first18 = k == 0
        if tape:
            layer.dir_proj._tape34 = tape[0]
        if pack35:
            layer.dir_proj._pack35 = pack35[0]
        layer._trans18 = int(back[0][-1]) if back else None
        layer.use_fused_ops = True
        layer._use_seg = "seg" in flags
        layer._joint = "joint" in flags
        layer._transpose13 = transpose
        layer._front14 = int(front[0][-1]) if front else None
        layer.dir_proj._tune = "tune" in flags
        if "gate" in flags:
            if (
                layer.rbf_proj.in_features != 8
                or layer.rbf_proj.bias is None
                or layer.rbf_proj.out_features > 1024
            ):
                raise ValueError("Unexpected AlphaNet radial projection")
            layer._gate_w = layer.rbf_proj.weight.T.contiguous()
    if "rank" in flags:
        from alphanet.infer._accelerated.radial_rank import make_basis

        make_basis(model)
    if "lut" in flags:
        from alphanet.infer._accelerated.hermite import install_table

        install_table(model)
    model._use_jac = "jac" in flags
    if polynomial and polynomial[0].startswith("poly"):
        from alphanet.infer._accelerated.scalar_polynomial import install

        install(model, degree=int(polynomial[0][-1]))
    elif polynomial:
        from alphanet.infer._accelerated.scalar_codegen import install

        install(model, degree=int(polynomial[0][-1]), layout=int(polynomial[0].startswith("warp")))
    if mode not in ("fused", "partial"):
        from alphanet.infer._accelerated.folded_phase import install_folded_phase

        install_folded_phase(model)
    if mode in ("phase", "split", "bf3", "fp3"):
        from alphanet.infer._accelerated.phase_kernel import install_phase_kernel

        install_phase_kernel(model)
        for layer in model.message_layers:
            layer._use_phase_aggregate = True
    if mode in ("split", "bf3", "fp3"):
        from alphanet.infer._accelerated.split_gemm import install_split_gemm

        install_split_gemm(model, {"bf3": "bf16x3", "fp3": "fp16x3", "split": "tf32x3"}[mode])
    model._fast_mode = mode
    model._tile = tile
    model._capture_edges = capture
    model._stream_edges = stream
    if backend:
        if backend[0].startswith("gemm_"):
            from alphanet.infer._accelerated.projection_gemm import install
        else:
            from alphanet.infer._accelerated.cublas import install
        install(model, backend[0][5:])
    if packed:
        from alphanet.infer._accelerated.activation_cache import install

        install(model, int(packed[0][5:]))
        model._store17 = subset[0][5:] if subset else "jzd"
    if residual:
        from alphanet.infer._accelerated.activation_cache import install

        install(model, 16)
        del model._stash17
        model._res18 = residual[0][5:]
        for layer in model.message_layers:
            layer.dir_proj._res18 = "z" in model._res18
            layer._res18 = "d" in model._res18
    if narrow:
        from alphanet.infer._accelerated.projection_tiles import install

        def pair(label):
            parts = label.split("-")
            if len(parts) not in (1, 2):
                raise ValueError("Expected narrow_forward-backward[_phaseF-phaseB]")
            return tuple(parts) if len(parts) == 2 else label

        first, _, second = narrow[0][7:].partition("_")
        install(model, pair(first), pair(second) if second else False)
        if auto_gate:
            if first.split("-")[0] not in ("tile", "wide", "short"):
                raise ValueError("Use a narrow FP16x3 forward kernel with gate38")
            for layer in model.message_layers:
                layer.diagonal[0].weight._gate38 = int(auto_gate[0][-1])
    if local:
        from alphanet.infer._accelerated.local_descriptor import install

        install(model, int(local[0][-1]))
    if emit54:
        from alphanet.infer._accelerated.descriptor_split import install

        install(model, emit54[0][6:])
    if center66:
        from alphanet.infer._accelerated.radial_anchors import install

        install(model, center66[0][8:])
    if delta60 or slope63:
        from alphanet.infer._accelerated.gate_cache import install

        install(model, delta60[0] if delta60 else None, slope63)
    if save51:
        for layer in model.message_layers:
            layer.diagonal[0].weight._save51 = 24 if save51[0][-1] == "a" else 20
    if summation:
        for layer in model.message_layers:
            layer.dir_proj._sum62 = REDUCTIONS[summation[0]]
    if inherited:
        from alphanet.infer._accelerated.hidden_pair import install

        install(model, inherited[0])
    if schedule45:
        for layer in model.message_layers:
            layer.dir_proj._sched45 = True
    if split43:
        from alphanet.infer._accelerated.split_projection import install

        install(model, split43[0][7:])
    if nodes32:
        from alphanet.infer._accelerated.node_ops import install

        install(model, nodes32[0][6:])
    return model


def _weights(model, sij, frame, edges, bounds, hidden, radial, reduced=None):
    if hasattr(model, "_local21") and reduced is not None:
        from alphanet.infer._accelerated.local_descriptor import packed

        return packed(model, sij, frame, edges, bounds, reduced)
    args = sij, frame, edges[1], edges[0], model.lin, model.hidden_channels
    if hasattr(model, "_local10"):
        from alphanet.infer._accelerated.scalar_codegen import polynomial

        a, b = polynomial(model, sij, frame, edges[1], edges[0])
    elif hasattr(model, "_poly7"):
        from alphanet.infer._accelerated.scalar_polynomial import polynomial

        a, b = polynomial(model, sij, frame, edges[1], edges[0])
    elif model._use_jac:
        from alphanet.infer._accelerated.local_jac import local_mlp

        a, b = local_mlp(*args)
    else:
        a, b = _fused_ops.fused_scalarization_mlp(*args, inference_only=True)
    if hasattr(model, "_radial_basis"):
        if reduced is None:
            reduced = torch.nn.functional.linear(torch.cat((hidden, radial), -1), model._radial_basis)
        if model._pack_features:
            from alphanet.infer._accelerated.packed_features import pack_features

            return pack_features(a, b, bounds, reduced)
        return torch.cat((torch.cat((a, b), -1) * bounds, reduced), -1)
    return torch.cat((torch.cat((a, b), -1) * bounds, hidden, radial), -1)


def edge_forces(model, data):
    """Returns dE/d(vector), with the same pair convention as the original wrapper."""
    if model.training or not torch.is_grad_enabled() or torch.is_autocast_enabled():
        raise RuntimeError("Fast ML-IAP requires eval mode, input gradients and no autocast")
    if not _fused_ops.supports(data["vectors"], model.a):
        raise ValueError("Keep inputs and model in CUDA FP32")
    if model._capture_edges and int(data["natoms"][0]) == data["positions"].size(0):
        with torch.cuda.device(model.a.device):
            if model._buffer:
                return _buffer_replay(model, data)
            return _replay(model, data)
    return _evaluate(model, data)


def _buffer_replay(model, data):
    """Keep padded edges entirely in their own disconnected component.

    One extra site absorbs all padding. It is excluded before the energy
    reduction. Never append zero-length edges or change a real neighbor mean.
    If the cached capacity is exceeded run all real edges without capture.
    """
    n, e = data["positions"].size(0), data["vectors"].size(0)
    if e == 0 or n == 0:
        return _evaluate(model, data)
    if not hasattr(model, "_buffer_size"):
        model._buffer_size = (n, ((e + max(1, e // 24) + 127) // 128) * 128)
    sites, cap = model._buffer_size
    if n != sites or e >= cap:
        return _evaluate(model, data)
    # Preallocate the input buffers independently from the graph's static
    # tensors. The copy is tiny relative to the per-edge hidden states.
    keys = ("vectors", "node_attrs", "edge_index")
    signature = tuple((data[k].dtype, data[k].device) for k in keys)
    if not hasattr(model, "_pad_data"):
        fixed = dict(
            positions=data["positions"].new_empty((n + 1, 3)),
            node_attrs=data["node_attrs"].new_empty(n + 1),
            edge_index=data["edge_index"].new_empty((2, cap)),
            vectors=data["vectors"].new_empty((cap, 3)),
            natoms=(n + 1, n + 1),
            _real_count=n,
        )
        model._pad_data = signature, fixed
    known, fixed = model._pad_data
    if signature != known:
        return _evaluate(model, data)
    fixed["node_attrs"][:n].copy_(data["node_attrs"].detach())
    fixed["node_attrs"][n:].fill_(14)
    fixed["edge_index"][:, :e].copy_(data["edge_index"].detach())
    fixed["edge_index"][:, e:].fill_(n)
    fixed["vectors"][:e].copy_(data["vectors"].detach())
    fixed["vectors"][e:].fill_(1.25)
    energy, site, pairs = _replay(model, fixed)
    return energy, site, pairs[:e]


def _replay(model, data):
    """Cache one exact shape, never MPI exchanges. Fall back on a size change."""
    keys = ("vectors", "node_attrs", "edge_index")
    sig = tuple((data[k].shape, data[k].dtype, data[k].device) for k in keys)
    if not hasattr(model, "_edge_graph"):
        n = data["positions"].size(0)
        fixed = {k: data[k].detach().contiguous().clone() for k in keys}
        fixed.update(natoms=(n, n), positions=data["positions"].detach().new_empty(n, 3))
        if "_real_count" in data:
            fixed["_real_count"] = data["_real_count"]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                _evaluate(model, fixed)
        side.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            outputs = _evaluate(model, fixed)
        model._edge_graph = sig, graph, fixed, outputs
    known, graph, fixed, outputs = model._edge_graph
    if sig != known or data["positions"].size(0) != fixed["natoms"][0]:
        return _evaluate(model, data)
    for k in keys:
        fixed[k].copy_(data[k].detach())
    graph.replay()
    model._graph_hits += 1
    return tuple(t.clone() for t in outputs)


def _node_update(fte, kr, ki, eps, s, vec, qr, qi, observer=None):
    # The complex branch never feeds the message layers or FTE. Its
    # recurrence can be limited to the sites read by the scalar head.
    sq = s[: len(qr)] if len(qr) != len(s) else s
    if hasattr(fte, "_q32") and not getattr(fte, "phase_width", 0.0):
        from alphanet.infer._accelerated.node_ops import quantum

        real, imag, norm = quantum(fte, sq, qr, qi, eps)
        if observer is not None:
            observer.quantum(norm)
        ds, dv = fte(s, vec)
        return s + ds, vec + dv, real, imag
    n, c = qr.shape
    mr = (sq @ kr.flatten(1)).view(n, c, c)
    mi = (sq @ ki.flatten(1)).view_as(mr)
    qr, qi = qr.unsqueeze(-1), qi.unsqueeze(-1)
    real = (mr.bmm(qr) - mi.bmm(qi)).squeeze(-1)
    imag = (mr.bmm(qi) + mi.bmm(qr)).squeeze(-1)
    if getattr(fte, "phase_width", 0.0):
        norm = (
            torch.sqrt(
                smooth_floor(real.square() + imag.square(), eps**2, torch, getattr(fte, "cinf", False))
            )
            + eps
        )
    else:
        norm = torch.linalg.vector_norm(torch.stack((real, imag), -1), dim=-1) + eps
    if observer is not None:
        observer.quantum(norm)
    ds, dv = fte(s, vec)
    return s + ds, vec + dv, real / norm, imag / norm


def _evaluate(model, data):
    z, edges = data["node_attrs"], data["edge_index"]
    r = data["vectors"].detach().requires_grad_()
    ptr = data.get("lammps_ptr")
    n, total = int(data["natoms"][0]), data["positions"].size(0)
    h = model.hidden_channels
    if total != n and ptr is None:
        raise ValueError("Ghost atoms require a LAMMPS exchange object")

    def exchange(t):
        if total == n:
            return t
        return model.handle_lammps(t, ptr, (n, total))

    dist = r.norm(dim=1)
    width = getattr(model, "phase_width", 0.0)
    bounds = envelope(dist, model.cutoff, width, torch, getattr(model, "cinf", False))
    bounds = bounds[:, None]
    direction = r / (dist[:, None] + model.eps)
    smooth = getattr(model, "smooth_cutoff", False)
    i = edges[1]
    if smooth:
        count = weight_sum(
            scatter(bounds, i, dim=0, dim_size=total),
            model.eps,
            width,
            torch,
            getattr(model, "cinf", False),
        )
        mean = scatter(r * bounds, i, dim=0, dim_size=total) / count
    else:
        mean = scatter(r, i, dim=0, dim_size=total, reduce="mean")
    cross = torch.cross(r, mean[i], dim=-1)
    frame = torch.stack((direction, cross, torch.cross(direction, cross, dim=-1)), -1)

    z0 = model.z_emb_ln(model.z_emb(z))
    tabulated = hasattr(model, "_radial_table")
    radial = dist if tabulated else model.radial_emb(dist)
    stream, weight = None, None
    if model._stream_edges:
        from alphanet.infer._accelerated.stream_edges import embeddings, partition

        blocks = partition(edges, model._tile, total)
        s, s0, sij = embeddings(model, blocks, z, z0, n, total, exchange, radial, bounds, direction)
        stream = model, blocks, sij, bounds, frame
    else:
        reduced = None
        if tabulated:
            from alphanet.infer._accelerated.hermite import lookup

            hidden = lookup(model, dist, 0, 176)
            radial = lookup(model, dist, 176, 8)
            reduced = lookup(model, dist, 184, 32)
        else:
            hidden = bounds * model.radial_lin(radial)
        s = model.neighbor_emb(z, z0, edges, hidden, True)[:n]
        s0 = exchange(s)
        sij = model.S_vector(s0, direction.unsqueeze(-1), edges, hidden, True)[:n]
        sij = exchange(sij.reshape(n, 3 * h)).reshape(total, 3, h)
        weight = _weights(model, sij, frame, edges, bounds, hidden, radial, reduced)
        del hidden, reduced
    vec = s.new_zeros(n, 3, h)
    qr, qi = (z0[:n] @ model.kernel1).chunk(2, -1)
    rope = None
    for k, (layer, fte, kr, ki) in enumerate(
        zip(model.message_layers, model.FTEs, model.kernels_real, model.kernels_imag)
    ):
        if k == 0:
            x, v, phase = s0, s.new_zeros(total, 3, h), None
        elif total == n:
            x, v, phase = s, vec, rope
        else:
            # Both fields fit inside the original 3H exchange width.
            x, phase = exchange(torch.cat((s, rope), -1)).split(h, -1)
            v = exchange(vec.reshape(n, 3 * h)).reshape(total, 3, h)

        args = x, v, edges, radial, weight, direction, phase, bounds if smooth else None
        if model._tile or getattr(layer, "_use_phase_aggregate", False):
            from alphanet.infer._accelerated.tiled_message import tiled_layer

            rope, ds, dv = tiled_layer(layer, *args, model._tile, model._fast_mode == "fused", stream)
        else:
            rope, ds, dv = layer(*args, inference_only=model._fast_mode == "fused")
        s, vec, rope = s + ds[:n], vec + dv[:n], rope[:n]
        if stream is not None or model._node_recompute:
            from alphanet.infer._accelerated.stream_edges import node_replay

            s, vec, qr, qi = node_replay(_node_update, (fte, kr, ki, model.eps), s, vec, qr, qi)
        else:
            s, vec, qr, qi = _node_update(fte, kr, ki, model.eps, s, vec, qr, qi)

    out = model.last_layer(s) + model.last_layer_quantum(torch.cat((qr, qi), -1)) / model.chi1
    per_atom = model.a[z[:n]] * out.squeeze(-1) + model.b[z[:n]]
    if has_moments(model):
        per_atom = per_atom + torch_moment(model, r, dist, edges[1], total)[:n]
    if "_real_count" in data:
        per_atom = per_atom[: data["_real_count"]]
    energy = per_atom.sum()
    (grad,) = torch.autograd.grad(energy, r)
    return energy.detach(), per_atom.detach(), grad
