# Security policy

## Reporting a vulnerability

**Please do not open a public issue.** Use
[Report a vulnerability](https://github.com/GenomicAI/truecell/security/advisories/new) on
the repository's Security tab. Only the maintainers can see it. Anyone can report one.

Tell us which version you use, how to reproduce the problem, and what an attacker could do
with it. Do not include patient data. We will tell you whether we can confirm it, and let you
know when a fix is released. Please keep it private until then.

## Supported versions

Security fixes go into the newest release on
[PyPI](https://pypi.org/project/truecell/). Older versions do not get them.

## Opening files from others

Objects saved with Python's `pickle` can run code when they are opened, whichever library
made them. Only open a pickled Truecell object if you trust where it came from. To exchange
data with others, use `.h5ad` files or the original count matrices.

A wrong result is not a security problem: please use the bug form for it.
