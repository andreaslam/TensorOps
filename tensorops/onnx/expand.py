"""Replaces operators by their definitions in ONNX, until only operators we have are left.

The onnx package has a tool for this (`onnx.inliner`). As of 1.23 it forgets settings that were left at their
default, which silently changes the answer, and it crashes if an optional input is left out.
"""

from collections import namedtuple

from .registry import STANDARD, find, onnx

MAX_ROUNDS = 20  # How deep definitions may be nested.

# A node, and the version of ONNX that its operator belongs to. Definitions can be older than the model.
Step = namedtuple("Step", "node opset")


def expand(model, known=find) -> list[Step]:
    """The nodes of a model, with every one that is not `known` replaced by its definition if it has one."""
    opset = opset_of(model)
    steps = [Step(node, opset) for node in model.graph.node]
    ours = {(f.domain, f.name, f.overload): f for f in model.functions}
    taken = _names(model)
    for _ in range(MAX_ROUNDS):
        types = None
        out = []
        for step in steps:
            if known(*step):
                out.append(step)
                continue
            if types is None:
                types = _types(model, steps)
            node = step.node
            body = ours.get((node.domain, node.op_type, node.overload)) or _definition(step, types)
            out += [step] if body is None else _replace(step, body, taken)
        if len(out) == len(steps) and all(a is b for a, b in zip(out, steps)):
            break
        steps = out
    return steps


def opset_of(model, domains=STANDARD, default=1):
    return max((o.version for o in model.opset_import if o.domain in domains), default=default)


def _names(model):
    graph = model.graph
    names = {v.name for v in [*graph.input, *graph.output, *graph.initializer]}
    return names | {name for node in graph.node for name in [*node.input, *node.output]}


def _types(model, steps):
    """The type of every value, as far as ONNX can tell. Some definitions depend on them."""
    o = onnx()
    so_far = o.ModelProto()
    so_far.CopyFrom(model)
    del so_far.graph.node[:]
    so_far.graph.node.extend(step.node for step in steps)
    try:
        so_far = o.shape_inference.infer_shapes(so_far)
    except Exception:  # It gives up on mistakes in the model, which we report better ourselves.
        pass
    graph = so_far.graph
    types = {t.name: o.helper.make_tensor_type_proto(t.data_type, t.dims) for t in graph.initializer}
    return types | {v.name: v.type for v in [*graph.value_info, *graph.input, *graph.output]}


def _definition(step, types):
    """The definition of an operator as a FunctionProto, or None. Also fills in the node's defaults."""
    o, (node, opset) = onnx(), step
    if node.domain not in STANDARD:
        return None
    try:
        schema = o.defs.get_schema(node.op_type, opset)
    except o.defs.SchemaError:
        return None
    given = {a.name for a in node.attribute}
    defaults = [a.default_value for a in schema.attributes.values() if a.name not in given]
    node.attribute.extend(value for value in defaults if value.name)

    def newest(versions):
        return max((v for v in versions if v <= opset), default=None)

    if (found := newest(schema.function_opset_versions)) is not None:
        raw = schema.get_function_with_opset_version(found)
    elif (found := newest(schema.context_dependent_function_opset_versions)) is not None:
        inputs = [types.get(name, o.TypeProto()).SerializeToString() for name in node.input]
        raw = schema.get_context_dependent_function_with_opset_version(found, node.SerializeToString(), inputs)
    else:
        return None
    return o.FunctionProto.FromString(raw) if raw else None


def _replace(step, body, taken) -> list[Step]:
    """The nodes of a definition, with the names and settings of the node they replace."""
    node = step.node
    count = 1
    while any(name.startswith(f"{node.op_type}{count}/") for name in taken):
        count += 1
    prefix = f"{node.op_type}{count}/"
    taken.add(prefix)

    names = {"": ""}
    for i, name in enumerate(body.input):
        names[name] = node.input[i] if i < len(node.input) else ""
    for i, name in enumerate(body.output):
        names[name] = (node.output[i] if i < len(node.output) else "") or prefix + name

    settings = {a.name: a for a in [*body.attribute_proto, *node.attribute]}
    out = []
    for inner in body.node:
        new = onnx().NodeProto()
        new.CopyFrom(inner)
        new.input[:] = [names.get(name, prefix + name) for name in inner.input]
        new.output[:] = [names.get(name, prefix + name) for name in inner.output]
        del new.attribute[:]
        for attribute in inner.attribute:
            if not attribute.ref_attr_name:
                new.attribute.append(attribute)
            elif attribute.ref_attr_name in settings:
                new.attribute.add().CopyFrom(settings[attribute.ref_attr_name])
                new.attribute[-1].name = attribute.name
        out.append(Step(new, opset_of(body, default=step.opset)))
    return out
