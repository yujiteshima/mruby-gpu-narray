# test/spinel: the binding for Spinel

Programs that run the binding for Spinel (`gpu_narray.rb` at the root of the
repository) over the core, with `spin test`. Each `test/*.rb` is one program.
Its output must equal its `test/*.rb.expected`, byte for byte.

| Program | What it runs | mruby too |
|---|---|---|
| `arrays_test.rb` | `new`, `zeros`, `ones`, `seq`, `fill`, `cast` from Arrays and from arrays, `[]`, `head`, `to_a`, `inspect`, empty arrays, and a subclass that keeps its class | Yes |
| `arithmetic_test.rb` | `+ - * /` between arrays and with numbers, broadcasting, wrapping around, `-@`, the dtype and the class of each result, `sum` and `mean` | Yes |
| `slicing_test.rb` | `[]` with Integers, Ranges and `true`, in up to four dimensions, and `reshape` | Yes |
| `errors_test.rb` | Every error that the bindings raise, and those of the core that they pass on: class and message. Arrays without a buffer (`dup`, `clone`, `allocate`), and arguments read as mruby reads an Integer or a Float | Yes |
| `spectra_test.rb` | `GPU::SComplex`, `rfft`, `fft2`, `ifft2`, `real`, `magnitude`, `power_spectrum`, `fftfreq` | Yes |
| `memory_test.rb` | 2,000 rounds of temporaries with a collection every 64 arrays, chains of temporaries through the transforms, every result checked | Yes |
| `big_integers_test.rb` | Integers past 64 bits: they wrap around, are a float32 in an `SFloat`, and are out of range as a scalar, an extent and an index | Yes |
| `npy_test.rb` | `.npy` round-trip save/load for all four real dtypes and `GPU::SComplex` (1D/2D/3D), empty arrays, subclasses, `GPU::NpyError`, and argument validation | Yes |
| `binding_test.rb` | What only the binding for Spinel has: `GPU::NANative`, `GPU::NArray.wrap`, `#handle`, the finalizer that `#adopt` sets, and `#adopt` refusing an array that has a buffer | No |

This directory is a spin application, because `spin test` runs the programs
in `test/` of the directory it runs in. Its `spin.toml` names the repository
root as the package `gpu_narray`, so the programs run the core and the
binding of this checkout, and spin takes mruby-gpu-runtime from its `main`
branch, as the mruby build does. `spin test` writes no `spin.lock` here, and
none is committed: a library leaves the commit of its dependency to the
application.

## Running them

Build Spinel at the commit that CI uses (`SPINEL_COMMIT` in
`.github/workflows/ci.yml`). Building it needs a Ruby with Prism (3.4 or later):

```sh
git clone https://github.com/matz/spinel.git
cd spinel && git checkout <SPINEL_COMMIT> && make deps && make && make install PREFIX=$HOME/spinel
```

Then, from this directory:

```sh
export PATH=$HOME/spinel/bin:$PATH
export XDG_CACHE_HOME=$PWD/.cache    # spin's caches, kept apart from other checkouts
spin test                            # 9/9 passed
```

On macOS with Homebrew's Vulkan loader, add
`CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib`. On Linux, the
Vulkan loader's development files (`libvulkan-dev`).

spin keeps the core it compiled, and the runtime it fetched, under
`XDG_CACHE_HOME`, by package and version. Another checkout of this gem at
version 0.2.0 shares them unless it sets its own `XDG_CACHE_HOME`, as above
and in CI.

A program that changes what it prints needs its `.expected` written again.
`spin test --regen` cannot do it, because it runs the programs under CRuby,
which has no binding. Run the built program instead, and read the difference
before you commit it:

```sh
spin test arrays_test.rb; ./build/test/arrays_test > test/arrays_test.rb.expected 2>&1
```

## With the stress switch

CI runs the programs once more with `GPU_CORE_GC_STRESS=1`. mruby-gpu-runtime's
core then also collects before every creation of a buffer, so a binding that
leaves an array in use unreachable fails at once:

```sh
GPU_CORE_GC_STRESS=1 spin test    # 9/9 passed
```

Every program prints the same with it, and none skips itself.

## Both forms

The programs marked "mruby too" use only what both forms have, and start
with `require "gpu_narray" if RUBY_ENGINE == "spinel"`, so mruby runs them as
they are and must print the same bytes. Use an mruby built with this gem, as
CI builds it, with the default gembox (`big_integers_test.rb` needs
mruby-bigint):

```sh
for t in arrays_test arithmetic_test slicing_test errors_test spectra_test memory_test big_integers_test npy_test; do
  <mruby build>/bin/mruby test/spinel/test/$t.rb | diff test/spinel/test/$t.rb.expected -
done
```

CI does this in this gem's own suite (`TWIN_TESTS`), with mruby 3.4.0 and
4.0.0, and once more with `GPU_CORE_GC_STRESS=1`. It fails if mruby ends a
program with a status other than 0. A program cannot skip itself under mruby,
whose default gembox has no `exit`: with the switch it prints its
`.expected` there too.

## Without spin, on a machine without Spinel

`spin pack` writes a directory that builds a program from C alone, with a C
compiler and `make`. Run the `spin` of Spinel's build tree, `bin/spin` in the
clone: the tree that `make install` writes has no C sources of Spinel's
runtime, and `spin pack` stops there with "no runtime sources". It packs
`bin/*.rb`, not tests, so copy the program first. Give it a directory
outside this repository with `--out`: a pack gets a copy of every header
under the package root, which is the repository, so a pack written into
`build/pack/` would go into each pack made after it.

```sh
mkdir -p bin && cp test/spectra_test.rb bin/
<the clone of spinel>/bin/spin pack spectra_test --out ~/packs/spectra_test
cd ~/packs/spectra_test && make && ./spectra_test
```

Git ignores `bin/`, `build/` and `.cache/` here. Never commit a pack.

## Rules for the programs

- Print nothing that depends on the machine: device names, memory in bytes,
  counts that a collector decides. `memory_test.rb` prints whether a count
  stays under a bound, not the count.
- Print no Float: `Float#to_s` differs between Spinel and mruby. A float32
  result is printed as Integers, each value times a scale and rounded, from
  inputs whose exact results are whole at that scale, so that no rounding
  falls near .5 on any device. Or it is compared with `==` where float32 holds
  the value exactly, and the answer is printed.
- Print through `puts`, not `p`: mruby 3.4 buffers `p` apart from `puts`, and
  in a file their lines come out of order. The programs that print values
  define `show`, which prints `inspect` through `puts`.
- `GPU::Native` and `GPU::NANative` are spelled out. Spinel does not follow a
  constant that names a module (`N = GPU::Native`) to its functions or its
  constants.
- A program prints the same with `GPU_CORE_GC_STRESS=1`. A program that only
  Spinel runs may skip itself then, with exit status 77 and a reason that
  names `GPU_CORE_GC_STRESS`; a program that mruby runs too cannot ("Both
  forms"). None skips today.
- Make no Range that the two forms treat apart. Spinel refuses to build a
  Range with a bound past 64 bits. A Range with ends of two classes, such as
  `0.."1"`, raises when it is made, before the binding sees it, and not
  alike: mruby raises `ArgumentError: bad value for range`, Spinel its own
  `TypeError: no implicit conversion of String into Integer`. The binding's
  TypeError for a Range index whose ends are not Integers comes with ends of
  one class, such as `0.5..1.5`, and is the same in both.
- A subclass of the array classes defines no `initialize`. In mruby, `new` is
  a method of `GPU::NArray` written in C, which never calls `initialize`; in
  Spinel, `new` is Ruby's, which calls it. A subclass's own `initialize` would
  run in Spinel only. `arrays_test.rb`'s `Pixels` defines none.
- No method name, in any class, gets an Integer past 64 bits anywhere in the
  program. Spinel types a parameter from the calls of every method of that
  name. If they pass only Integers, one of them past 64 bits, the parameter
  becomes a big Integer, and a call with an Integer that fits finds no method
  when Spinel types its receiver as one of several classes: NoMethodError.
  Spinel gives one class to an array straight from `new`, and can give
  several to the result of a method. So `c = a.rfft; c.power_spectrum(4)`
  meets it, as `fft2.power_spectrum(4)` does. In a program with
  `c.power_spectrum(2**64)`, mrblib's `GPU::SFloat#power_spectrum(3)` meets
  it too, on `GPU::SFloat.new(8).seq`. This is Spinel's (at `SPINEL_COMMIT`),
  not the binding's. `errors_test.rb` and `big_integers_test.rb` give such
  Integers, to test them, and keep clear of the bug. `errors_test.rb` gives
  each name that gets one nil as well, which keeps the parameter boxed, as a
  Float would. `big_integers_test.rb` gives them to names that take `*args`,
  get a Float as well, or get no Integer that fits through an array of
  several classes.
- Make no `-(2**63)` from `2**63`. mruby-bigint keeps it a big Integer, which
  the mruby form treats as past 64 bits, and the Spinel form as an int64_t: as
  an extent, for one, the two raise different messages. Write
  `-9223372036854775807 - 1`, a plain Integer in both.
