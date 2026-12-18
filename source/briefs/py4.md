## Classes are namespaces with behaviour

A class bundles state (attributes) with operations (methods). Underneath, it is a namespace: a dict of names stored on the class object. When you write `obj.attr`, Python looks in the instance's own `__dict__` first, then in its class, then in the base classes in **method resolution order** (`type(obj).__mro__`). A method is a function stored on the class. Accessing it through an instance produces a **bound method** that inserts the instance as the first argument, so `v.norm()` is `Vector.norm(v)`.

```python
class Counter:
    total = 0                 # class attribute, shared by every instance
    def __init__(self):
        self.n = 0            # instance attribute
    def inc(self):
        self.n += 1
        Counter.total += 1
```

:::pitfall Mutable class attributes
`items = []` at class level is shared by every instance, exactly like a mutable default argument. Initialise per-instance state in `__init__`.
:::

## The data model: plugging into the language

The power of Python's object system comes from the **data model**: special "dunder" methods that let your objects take part in the language's own syntax.

| You write | Python calls |
|---|---|
| `a + b` | `a.__add__(b)`, then `b.__radd__(a)` if the first returns `NotImplemented` |
| `len(x)`, `x[i]` | `x.__len__()`, `x.__getitem__(i)` |
| `for v in x` | `iter(x)`, i.e. `x.__iter__()`, then `next` until `StopIteration` |
| `a == b` | `a.__eq__(b)` |
| `f(x)` on an instance `f` | `type(f).__call__(f, x)` |
| `repr(x)` | `x.__repr__()` |
| `with x:` | `x.__enter__()`, then `x.__exit__(...)` even if an exception is raised |

This is **protocol-based** (duck-typed) design: anything with `__len__` and `__getitem__` can be used as a sequence, whatever its class. PyTorch is built on it. A `Dataset` is any object with `__len__` and `__getitem__`. An `nn.Module` can be called like a function because it defines `__call__`, which runs registered hooks and then your `forward`. `torch.no_grad()` is a context manager whose `__exit__` restores gradient tracking even if your code raises an exception.

## How binary operators are dispatched

For `a + b`, Python runs this algorithm.

1. If `type(b)` is a *subclass* of `type(a)` and overrides `__radd__`, try `b.__radd__(a)` first. This lets a more specific type take control.
2. Otherwise call `a.__add__(b)`. If it returns anything other than `NotImplemented`, that's the result.
3. Otherwise call `b.__radd__(a)`. If that also returns `NotImplemented`, raise `TypeError`.

So `2 * v` first asks `int.__mul__(2, v)`, which doesn't know your class and returns `NotImplemented`, then asks `v.__rmul__(2)`. The rule for your own operators follows: **return** `NotImplemented` (don't raise) when given an operand you can't handle, so the other side gets its turn. `NotImplemented` is a special singleton, unrelated to the `NotImplementedError` exception.

:::example A numeric type that composes
```python
class Vec:
    def __init__(self, *xs): self.xs = tuple(float(x) for x in xs)
    def __mul__(self, k):
        if not isinstance(k, (int, float)): return NotImplemented
        return Vec(*(k * x for x in self.xs))
    __rmul__ = __mul__          # scalar multiplication is commutative
    def __repr__(self): return f"Vec{self.xs}"

2 * Vec(1, 2)      # int.__mul__ gives NotImplemented, then Vec.__rmul__: Vec(2.0, 4.0)
Vec(1, 2) * "a"    # both sides return NotImplemented, so TypeError
```
:::

## Equality and hashing: a contract

Dictionaries and sets rely on one invariant: **if `a == b` then `hash(a) == hash(b)`**. If equal objects hashed differently, a set could hold two "equal" elements, and a dict lookup could miss a key that is present. Python enforces part of this. If a class defines `__eq__` without `__hash__`, its `__hash__` is set to `None` and its instances become unhashable. Without `__eq__`, the default is identity: equal means "same object", and the hash comes from the identity.

Define `__hash__` only for objects that are logically **immutable**, and build it from the same fields `__eq__` compares, for example `hash(self.xs)`. If a hashed field could change while the object sits in a set, the object would be filed under the wrong slot and become unreachable. `@dataclass(frozen=True)` generates a consistent `__eq__` and `__hash__` for you.

:::check A class defines `__eq__` comparing a `name` field, and `__hash__` returning `id(self)`. What goes wrong?
Two distinct objects with the same name compare equal but almost certainly hash differently, which breaks the contract. A set can end up holding both of them, and `Thing("x") in s` will usually be `False` even when an equal object is already in `s`.
:::

## Iterators and generators

An **iterable** is anything `iter()` accepts. An **iterator** is an object with `__next__` (and an `__iter__` that returns itself). It produces values one at a time, remembers where it is, and is exhausted after one pass. A list is iterable but not an iterator, so you can loop over it twice. A file object is an iterator, so you can't.

A **generator function** (one containing `yield`) returns an iterator whose body runs lazily. It executes up to the next `yield`, hands out that value, and freezes its local state until `next` is called again:

```python
def batches(xs, size):
    for i in range(0, len(xs), size):
        yield xs[i:i + size]

def shuffled_epochs(xs, rng):
    while True:                       # an infinite stream is fine when it's lazy
        yield from rng.permutation(xs)
```

A generator uses $O(1)$ memory however many items it will eventually produce. That's how data loaders stream datasets larger than RAM, and how `range(10**12)` costs nothing. A generator expression `(f(x) for x in xs)` is the lazy counterpart of a list comprehension.

:::pitfall Exhaustion
`g = (x for x in data)`, then `sum(g)`, then `max(g)` raises `ValueError`, because `g` is already empty. If you need two passes, either materialise the values with `list(...)` or write a class whose `__iter__` returns a *fresh* generator each time. That's what a `Dataset` plus `DataLoader` does every epoch.
:::

:::check What does `zip(*[iter(range(6))] * 2)` produce, and why?
`[(0, 1), (2, 3), (4, 5)]`. The list contains the *same* iterator twice, so `zip` pulls alternately from one stream. Aliasing and laziness together give you a pairing idiom.
:::

## Designing types for machine learning

Good numeric types are small, immutable where possible, and honest about errors: raise `ValueError` on shape mismatches instead of silently truncating, as `zip` would. Supply a `__repr__` that lets you see what you have in a debugger. When you build a scalar autograd engine in the deep learning course, every arithmetic operator on a `Value` object will be defined exactly this way, and each one will also record a closure describing how to send gradients back to its inputs. Operator overloading plus closures is the whole mechanism behind `loss.backward()`.
