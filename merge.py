"""Reference arithmetic for Song et al. (2026), equations 1 and 2.

Supply matching, flattened parameter blocks. For a full checkpoint, iterate
over eligible tensors, keeping the same scalar per source for every tensor.
Copy excluded tensors from the base. This teaching code does not load Gemma,
train checkpoints, perform TPE search or assume a DARE dropout rate.
"""
from math import fsum, isfinite
from random import Random


def difference(adapted, base):
    """Subtract one corresponding base value from every adapted value."""
    if len(adapted) != len(base):
        raise ValueError('Blocks must use identical shapes and coordinate order.')
    return [float(a) - float(b) for a,b in zip(adapted,base)]


def dare(delta, drop_probability, rng):
    """Drop entries independently and rescale survivors (Yu et al., 2024).

    Call with a seeded random.Random instance for a reproducible illustration.
    The probability is a caller input, not an inferred experimental setting.
    """
    if not 0 <= drop_probability < 1:
        raise ValueError('Expected 0 <= drop_probability < 1.')
    keep = 1 - drop_probability
    return [float(v)/keep if rng.random() < keep else 0.0 for v in delta]


def merge(base, deltas, alpha):
    """Return one block of the candidate model. Include IT as a named source.

    deltas maps each source name to a vector from difference(), optionally
    transformed by dare(). alpha maps those same names to scalar coefficients.
    These coefficients are independent. Do not force their sum to one.
    """
    if set(deltas) != set(alpha):
        raise ValueError('Each delta needs exactly one matching weight.')
    if any(len(v) != len(base) for v in deltas.values()):
        raise ValueError('All blocks must have equal lengths.')
    if not all(isfinite(a) for a in alpha.values()):
        raise ValueError('Coefficients must be finite.')
    return [float(b) + fsum(alpha[k]*deltas[k][i] for k in deltas)
            for i,b in enumerate(base)]


def check():
    """Algebra checks only. These tiny inputs are test fixtures, not model data."""
    b = [1.,2.]
    c = [3.,1.]
    delta = difference(c,b)
    assert delta == [2.,-1.]
    assert merge(b,{'CPT':delta},{'CPT':0}) == b
    assert merge(b,{'CPT':delta},{'CPT':1}) == c
    assert merge(b,{'CPT':delta, 'IT':delta},{'CPT':1,'IT':-1}) == b
    assert merge(b,{'CPT':delta, 'IT':delta},{'CPT':1,'IT':1}) == [5.,0.]
    assert dare(delta,0,Random(1)) == delta
    assert dare(delta,.5,Random(1)) == [4.,0.]
    for args in [(b,{'x':delta},{}), (b,{'x':[1.]},{'x':1})]:
        try:
            merge(*args)
        except ValueError:
            continue
        raise AssertionError('Invalid merge accepted')
    print('All arithmetic and input validation checks passed.')


if __name__=='__main__':
    check()
