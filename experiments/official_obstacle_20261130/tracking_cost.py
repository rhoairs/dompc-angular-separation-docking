"""Add a local guide term to the unchanged Dynamic Objective cost terms."""
import inspect


def with_guide_cost(factory):
    source=inspect.getsource(factory)
    edits={
        "cost_x + cost_u\n":"cost_x + cost_u + model.local_guide_cost\n",
        "cost_x + cost_x_N\n":"cost_x + cost_x_N + model.local_guide_cost\n",
    }
    for old,new in edits.items():
        assert source.count(old)==1,old
        source=source.replace(old,new)
    namespace=dict(factory.__globals__)
    exec(compile(source,"<local guide cost adapter>","exec"),namespace)
    return namespace[factory.__name__]
