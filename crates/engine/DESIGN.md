# Athanor engine design

Athanor is an experimental JIT for a JavaScript subset, driven primarily by
0 A.D.'s random-map scripts. Oxc parses and resolves source; native code is the
only execution tier. There is no interpreter or bytecode representation.
Generic and optimized code both originate in the same semantic graph, although
compilation may also use a direct baseline path. The implementation changes
quickly: implemented mechanisms are described below, with longer-term goals
separated from current behavior. ECMAScript compatibility is not a promise.

The workspace README has build and map commands. `src/engine.rs` is the public
entry point, `src/jit/semantic/` owns the shared graph and transformations, and
`tests/` contains executable examples of supported behavior.

## Design goals

Athanor experiments with how much of a compiler different frontends and
backends can share. They share control flow, SSA values and the machinery for
rewriting the graph. Each dialect can express operations at the level where
its own analyses and transformations are most useful.

### Progressive lowering

A phase can establish a guarantee across the graph while leaving individual
operations at different levels of abstraction. For example, borrow analysis
needs to see which receiver keeps a property value alive. It runs before
helper lowering erases that relationship. The ownership planner then uses
those borrow proofs to settle ownership across the function. At that point
the graph can still contain property loads.

How far to lower an operation depends on its next consumer. Consider an
indexed load after the shared passes have chosen representations and lowered
ownership operations. AArch64 instruction selection can use the base, index
and element format directly (`jit/aarch64/select.rs`). Cranelift preparation
splits the same operation into an address calculation and a load
(`jit/cranelift/legalize.rs`). Both paths rely on the same earlier proofs.
Keeping the indexed form until this choice saves the native selector from
having to rediscover it in pointer arithmetic.

### Extending the compiler

The aim is to let a frontend introduce operations and teach shared analyses
about them incrementally. A backend can start with existing lowerings and
later select individual operations directly. The regex dialect already
exercises part of this design. Much of the optimizer still assumes JS
semantics, as described under [Dialects and regular expressions](#dialects-and-regular-expressions).

Specialization is a promising place to separate language policy from shared
machinery. JS determines what a receiver shape implies and which writes can
invalidate it. Placing guards and preserving a generic path are more general
problems. An ahead-of-time vectorizer could use the same strategy to run a
vector loop when a runtime check proves two buffers disjoint and a scalar
loop otherwise. Reusing region versioning for AoT compilation remains a design
goal. Athanor currently compiles at runtime.

The motivation for an ECS-like pass model is extensibility. A backend could
contribute information about supported addressing modes to an earlier
optimization, or a frontend could supply facts useful during instruction
selection. Passes would declare which components they read and write so the
compiler could derive analysis dependencies and invalidation. Today
`FunctionState` manages cached analyses and `semantic/pipeline.rs` explicitly
orders the passes.

## Embedding and lifetime

`Engine` owns the global environment, compiler/tiering state and function
registry. `compile` prepares source and executes its global initialization;
`compile_only` is for inspection without that execution. `call` invokes a named
function and returns an `OwnedValue`. An optional `Host` supplies file access
and printing; map-specific policy belongs to the runner, not the engine.

A `Value` is a copyable 64-bit token. Numbers are IEEE doubles with NaNs
canonicalized; tagged NaNs encode undefined, null, booleans, strings, objects
and an internal uninitialized value. Object and string tokens borrow their heap
allocation. `OwnedValue` retains the allocation and keeps its heap alive; cloning
retains and dropping releases. Its `value()` method returns a borrowed token,
which must only be used with its originating runtime while an owning handle is
alive. This also applies to arguments passed into the engine and environment.

Public boundaries check heap membership and liveness, but tokens have neither a
generation nor runtime identity. A stale token whose address was reused may be
accepted, including after the original runtime is dropped. Membership checks are
therefore not a substitute for the embedding lifetime contract. See `value.rs`,
`heap/owned.rs`, `environment.rs`, and `engine.rs`.

The heap is reference counted. Heap slots carry metadata used by generated code;
objects may store properties inline, and larger payloads use separate storage.
Array and string construction reuse empty backing buffers in power-of-two size
classes. Each heap caches up to 1 MiB per buffer kind, with at most 128 buffers
per class and a 64 KiB maximum buffer size. Buffers become reusable only after
disposal has released their contents; larger buffers are freed normally.
Releasing the last reference queues destruction. Draining processes a bounded
amount of work and releases outgoing edges incrementally; it is a work budget,
not a real-time latency guarantee. `Engine::drain_disposals` exposes a drain to
embedders. Reference cycles are not collected by this mechanism; the optional
cycle analysis in `heap/cycles.rs` reports them rather than reclaiming them.

## Language boundary

The parser accepts more syntax than the compiler implements. Unsupported forms
are rejected during lowering, often with a source span, rather than interpreted.
`jit/semantic/build.rs` and `jit/syntax.rs` are the authoritative checks; tests
show the currently implemented subset. Examples of explicit rejections include
array literal holes, object spread, optional calls, labelled
break/continue, and several destructuring and class forms. These are current
implementation boundaries, not necessarily permanent design decisions.

Supported constructs include closures, classes, generators, exceptions with
`catch`, arrays, typed arrays and a selection of native builtins. Support for a
construct does not imply all standard corner cases or builtins. The globals
installed by `builtins/globals.rs` and the implementations under `builtins/`
define the actual library surface. The runner's seeded random implementation
and synthetic map host are workload-specific. When investigating a discrepancy,
first distinguish rejected syntax, missing library behavior and a bug in a
supported path.

### Builtins

`builtins/mod.rs` declares native builtin identities, their exposure as globals,
namespace members, receiver methods or constructor statics, and their call and
optional construction handlers. The catalog generates static lookup matches and
exhaustive dispatch; it does not introduce a dynamic registry. A normal Rust
builtin needs a catalog entry and its implementation, without changes to the
engine, heap method-name lists, compiler passes or backends. Parameterized Math
and typed-array families share their dispatch routes.

`builtins/globals.rs` installs the catalog into each engine. The heap still owns
value storage and property mechanics, while the library owns method names and
behavior. JIT call helpers forward native calls and construction to the library;
handlers borrow their inputs and return owned results. Implementations still
use `JitCtx` for runtime services, allocation, callbacks and error propagation.

Compiler recognition of selected builtin identities remains an optional fast
path. Every builtin has a runtime implementation that works without recognition.
Adding dedicated IR operations is not a prerequisite for extending the library.
`builtins/setup.js` installs JS library functions using the normal closure and
compilation machinery. Only this trusted setup enables private intrinsics:
`$call` and `$callSpread` lower to ordinary call operations with explicit
receivers, `$defineHidden` installs a non-enumerable property, and
`$isOrdinaryArray` checks for an ordinary array. Their lowering
is required even without optimizations, and the names are not runtime globals.
Packed calls expose their targets to profiling and guarded inlining. A facility
for registering handwritten IR bodies is not implemented.

`Function.prototype.call`, `Function.prototype.apply` and
`Function.prototype.bind` are JS wrappers.
`apply` uses an argument-list helper; its ordinary
array path avoids an intermediate JS array. Argument lowering forwards fresh,
unmodified argument arrays directly and sinks materialization to an exclusive
fallback when needed. Fixed-argument calls can inline functions using `arguments`,
substituting a snapshot of the actual caller arguments. Closures and
native callables resolve inherited methods through the shared function prototype;
own closure properties take precedence. `apply` accepts array-like objects and
limits argument lists to 1,048,576 entries. Dynamic `Function` construction and
boxed `String` construction remain unsupported. Array index writes may grow the
backing storage with holes, with a 256 MiB limit; assigning a larger `.length`
remains unsupported.

Ordinary objects share a heap-owned `Object.prototype`, whose own prototype is
null. Object literals, lazy function prototypes, error objects and constructors
with a non-object `.prototype` use this root. `Function.prototype` inherits from
it, so closures and native functions see properties added to the object root.
Arrays share an empty-array `Array.prototype`, which inherits from
`Object.prototype`. Its native methods and constructor property are writable,
non-enumerable properties. Arrays reuse shapes and property transitions for
named own properties, allocating their named storage only when needed.

Primitive strings have a shared shape whose prototype is the heap-owned
`String.prototype`, an ordinary object inheriting from `Object.prototype`.
Each string keeps its existing payload and uses the shape in its slot header
for cached method reads. The cache guards the prototype's shape and loads the
current slot value. Length and in-range indices are read from the string.
A missing property read on a number returns `undefined`.

`Object()` and `new Object()` allocate an ordinary object for absent or nullish
arguments and preserve the identity of object arguments. Primitive boxing is
unsupported. Native functions have shaped own properties, including writable,
non-enumerable constructor statics. The Object, Function, Array and String
constructors reject assignment to their `prototype` property. The existing
Function prototype object is still not callable. Ordinary object layout is
unchanged, and allocation caches the default root shape; cached own-property
reads require no prototype traversal.

### Observable differences

Unicode scalar strings are an intentional semantic choice. Other differences
include current implementation gaps; these do not all define a permanent subset:

- Strings are UTF-8 and indexing and length count Unicode scalar values, not
  UTF-16 code units. For example, `'😀'.length` is 1 and `'😀'[1]` is
  `undefined`. Lone surrogate string literals are rejected. String methods and
  iteration also operate on scalars where implemented, including `charAt`,
  `charCodeAt`, `substring` and `substr`. `String.fromCharCode` decodes UTF-16
  arguments into valid Unicode, accepting surrogate pairs and rejecting unpaired
  surrogates.
- General object-to-primitive coercion is currently unsupported. Operations such as
  `[] + 1`, `+[]`, or `[] == true` stop with a runtime error instead of calling
  user conversion methods. Object identity comparisons still work; string
  concatenation has a special case for `Error` values.
- Detached ordinary calls receive `undefined` as `this`, including functions
  written without a strict directive. Member calls receive their evaluated
  base; arrows capture `this` lexically. Global script initialization receives
  `globalThis`.
- `Object.freeze` currently returns its argument without freezing objects or
  arrays. `Object.isFrozen` reports false for those values and true for
  primitives. Mutations after `freeze` therefore still succeed.
- JavaScript `throw` values and implemented language errors, including invalid
  calls, nullish property access and uninitialized binding reads, propagate to
  `catch`. `finally` runs on normal exits and JS abrupt completions, with a new
  abrupt completion replacing the pending one. Engine failures and unsupported
  runtime operations bypass JS handlers and return an error to the embedder.
  Parse and unsupported-syntax failures likewise occur outside JS handling.
- Property deletion reuses shape transitions and preserves remaining key order;
  array element deletion creates a hole without changing length. Deleting
  bindings, optional chains or global object properties remains unsupported.

Numbers use binary64, but exact agreement with JS integer arithmetic at precision
limits is not a design requirement. Integer optimizations may depart from JS
where its defined behavior becomes unhelpful, such as a loop whose increment
stops making progress because of floating-point rounding. Such cases are
outside the intended semantic guarantees, even though ECMAScript defines them;
this is not permission to change ordinary numeric behavior or compromise memory
safety. The exact boundary is not yet formalized. See `tests/semantics.rs`,
`tests/receivers.rs`, `tests/builtins.rs`, and `tests/ssa.rs` for current behavior.

Lexical bindings and global object properties have different semantics. Local
bindings can start uninitialized, and captures require shared cells where their
identity or lifetime escapes. Per-iteration scope handling matters for closures.
The global environment maintains bindings and revisions separately from heap
objects; generated code must not treat a cached global as immutable without the
appropriate guards. See `environment.rs`, `semantic/build.rs`, and the closure
and global-cache tests.

## From source to graph

Oxc's AST and semantic information drive graph construction. A graph has basic
blocks, instructions, values, block parameters and explicit terminators. Edges
pass arguments to block parameters, representing SSA merges without embedding
machine-specific phi instructions. Early graph operations still express JS
semantics, scopes, property access and calls; later operations describe runtime
layout and scalar machine operations. This is one progressively lowered graph,
not an independent high-level optimizer followed by a separate backend IR.

`semantic/pipeline.rs` is the ordering authority. Broadly:

1. Build and canonicalize a graph, promoting eligible bindings to SSA and
   simplifying JS expressions.
2. Plan inlining, call variants and specialization using available function
   bodies, effect summaries and observations. Apply guarded versioning and,
   where eligible, instrument loop OSR.
3. Lower JS operations and runtime accesses, with repeated simplification,
   load reuse and facts analysis. Lower cells, properties, typed storage,
   numeric dispatch and helpers.
4. Plan ownership while high-level information needed to prove borrows still
   exists. Lower storage and values, choose representations, insert boxing and
   conversions, then finalize runtime cleanup and ownership operations.
5. Lower any remaining operations the selected backend cannot consume directly.

Pass order is significant. Facts, control-flow and effect analyses are cached in
`FunctionState` and must be invalidated when transformations invalidate their
assumptions. Graph verification is performed at selected boundaries; additional
ownership verification is enabled by `JS_JIT_VERIFY=1`. Optimizations are more
restricted for generators and functions with exception handlers. Inspection
with `--after PASS` is useful when a fact, guard or operation
appears to disappear between stages.

Effects are part of correctness, not just profitability. A reused load or a
hoisted check is valid only while intervening operations cannot mutate what it
depends on. Call summaries and guarded identities permit more precise reasoning;
unknown calls must remain conservative. The graph's facts describe what is
proven on a path, whereas observations describe what has happened at runtime.
An observation alone cannot justify an unchecked operation.

Region admission does not require every call to have bounded effects. Guard
placement and motion check dependencies across the destination scope. Unknown
calls still clobber potentially affected memory, while type facts about an
available SSA value remain valid across calls.

## Dialects and regular expressions

The graph infrastructure is meant to host more than one source language. Blocks,
block parameters, terminators, values, representations, contracts and the passes
that only consult them are the shared core. DCE and LICM already reason through
`facts.is_pure`, and loop, parameter and trimming transforms do not inspect
operations. Each language contributes a dialect through a subenum of `Op`: JS
operations live in `Javascript(js::Op)`, alongside `Regex`, `LowLevel` and
`Aarch64`. The JS dialect owns its operation definitions, operand traversal,
contracts, result typing, representation requirements and listing under
`semantic/js/`. Shared queries dispatch to the dialect, while passes can inspect
its operations directly. Dialects contribute their own passes and lower towards
`LowLevel`. A shared graph is not the goal by itself; sharing the infrastructure
lets bodies from different frontends be combined, lets general passes apply
across them, and lets a path occasionally skip phases that another path needs.
The big enums (`Op`, `Value`, `Repr`) may grow dialect variants where that is
cleaner than overloading JS meanings.

Much of the core is still JS-shaped. Facts use JS value types, `Locations`
and `js::Access` model JS memory, and the inliner mixes body cloning with scopes,
`this` and captures. The JS subenum includes both language operations and JS
runtime operations such as shape checks and cached property accesses; these can
coexist with other dialects at different lowering stages. The remaining shared
JS assumptions are seams to generalize as another dialect needs them.

Regular expressions are the second dialect. They are the opposite of JS in most
respects: no dynamic types, heap or exceptions, machine integers throughout and
immutable inputs. Supported patterns compile through the `Regex` dialect
(`semantic/regex.rs`, `semantic/js/regexps.rs`), while unsupported patterns and
capture extraction fall back to `regress`, a backtracking interpreter.

- The frontend parses with `oxc_regular_expression` into a small regex IR and
  builds a DFA automaton. Patterns outside the supported subset (backreferences,
  lookaround, empty-matching quantified bodies, case-insensitive non-ASCII and
  similar) report a reason and stay on `regress`. The automaton is frontend
  analysis, like JS scoping, and is tested against `regress` without the graph.
- The regex dialect expresses the matcher as graph code: automaton states are
  blocks carrying the position as a parameter, with `Regex` ops (`Class`,
  `IsPattern`, `Test`, `Exec`) lowered to `LowLevel` range/byte checks in
  `lower_low_level`. Standalone matchers (`regex::matcher`) bind inputs to ABI
  parameters and return the match result; inline matchers (`regex::emit`) emit
  directly into a host builder.
- JS `.test` and `.exec` call sites with a profiled non-global regex are
  expanded in `semantic/js/regexps.rs` behind an `IsPattern` guard, allowing
  unused pure matches to be dropped and matched spans to avoid generic dispatch.
  Building `exec`, `match`, `split` and `replace` results stays in helpers,
  with captures recomputed by `regress` over the matched span.
- Remaining design intent includes extracting a generic body-splicing primitive
  shared with the JS inliner, choosing between branches and table lookups as a
  regex pass, and lowering regex earlier so generic host passes (bounds-check
  elimination, load combining, hoisting) apply across spliced matchers.

Validation follows the layers: frontend against `regress`, the standalone
regex graph against `regress`, and spliced against standalone code. The V8 v7
RegExp benchmark (`bench/v8-v7/regexp.js`) is the main workload; all but two of
its 237 executed patterns fit the automaton subset.


## Speculation, recovery and tiering

Initial code can collect observations at sites such as calls, property accesses
and numeric operations. Compilation uses the observations to choose guarded
specializations, including shape and type checks, direct calls, inlining and
region versions. A guard is a runtime condition; only the success path may use
its associated facts. When it fails, generated code must continue with correct
generic semantics, preserving already performed effects rather than restarting
an effectful computation indiscriminately.
Inlining selects a target for monomorphic call feedback; polymorphic method
calls track callee and receiver shape together so dispatch can inline observed
targets and select receiver-specific call variants while keeping a generic
fallback for unobserved pairs.

Region versioning prepares speculative proposals and explicit recovery boundaries
before preserving a generic graph snapshot. It visits loops from inner to outer,
then the function, rewriting candidates and materializing guards as CFG groups
with success edges, abstract bailout edges and a scope. Accepted child groups
remain opaque to parent rewriting. After each accepted candidate, a hoisting
driver moves eligible groups outward to a fixed point using the rewritten
graph's effects. The JS motion policy checks dependencies, invalidating effects
and shape-preserving overwrites; placement no longer relies on a separate graph
of optimistically rewritten calls. Proposal preparation, candidate rewrites,
CFG motion and JS motion policy live in `specialization/regions/assumptions.rs`,
`rewrites.rs`, `hoisting.rs` and `motion.rs` respectively.

Current insertion points and generic recovery targets are distinct. Moving a
guard retargets its bailout and live inputs to the enclosing generic boundary;
the old local failure edge becomes unreachable. Independent checks can move
separately, while compound validation CFGs stay atomic. Continuations and inline
generic copies are materialized only after planning and guard motion finish.

The compiler can create a generic region copy or extract a continuation from a
suitable graph boundary. Continuations receive the live values needed to resume
and may return values for dispatch back to the enclosing graph. Extraction has
explicit eligibility checks: for example, generators, handlers, certain frame
operations and heap views prevent it. Fallbacks and continuations are therefore
choices made under graph constraints, not a universal deoptimization facility.
Recovery continuations use the shared compiler's cheaper baseline runtime
lowering, including the generic loop bodies and drivers shared by resume points.
This policy is independent of the enclosing function's compilation tier.
The relevant implementation is in `semantic/specialization/regions/`,
`semantic/continuation.rs`, `semantic/boundary.rs`, and `semantic/guards.rs`.

Hot eligible loops can also use on-stack replacement. The planner identifies
natural loops with useful observations, computes live inputs, header parameters
and exits, and instruments a poll. A separately compiled loop receives that
state and returns an exit selection and live outputs; if transfer is unavailable
or declined, execution continues in the original loop. This is distinct from a
function-entry replacement and does not apply to every loop. See
`semantic/osr.rs` and `jit/osr.rs`.

The default `full` mode uses the shared compiler for initial code. With
`JS_JIT_OPT=baseline`, eligible AArch64 functions use the direct baseline
compiler. Other functions use the shared compiler with reduced optimization.

Direct AArch64 baseline code has an experimental entry into this machinery.
Hot loop headers request an observing continuation covering the rest of the
function. Extraction restores the active bindings and live values, then promotes
locals to SSA and compiles generic code with observations and normal loop OSR.
The baseline frame keeps its inputs alive until the continuation returns, then
forwards its final result. Continuations can compile synchronously or in the
background; baseline execution continues while a background request is pending.
This currently excludes script initializers, captured binding state, generators,
handlers and resumes that still require the original argument or closure frame.
Cold baseline compilation discovers headers and preserves a graph snapshot,
deferring transfer analysis until a header becomes hot. `JS_JIT_OSR=0` disables
both transfers.

Baseline functions also request regular whole-function compilation after 128
calls by default, including functions emitted through the shared compiler. This
upgrade does not require observations or loop OSR. Background mode keeps the
baseline entry available until publication; synchronous mode compiles when
dispatch next needs the function. The replacement gathers feedback and uses normal specialization,
recompilation and loop OSR. `JS_JIT_BASELINE_WARMUP`
(`EngineOptions::baseline_warmup`) selects the call threshold; zero disables the
call trigger.

The experimental transfer state and request types live in `jit/baseline_tiering.rs`.
Its compiler, tiering, finalization and AArch64 emission code lives in dedicated
child modules; baseline continuation extraction lives in `semantic/osr/baseline.rs`.
The shared paths retain the configuration, dispatch and publication hooks.

Background compilation uses a queue with tickets and dependencies. Workers
produce unpublished code and associated data; the execution side publishes
completed replacements. The engine retains the code and metadata needed by
existing entries while calls or recovery paths can still refer to them. Runtime
state and cache ownership must not be silently shared with worker compilation.
See `jit/recompile.rs`, `jit/compiler.rs`, and the tiering and entry machinery.

## Heap access and ownership in generated code

Shapes describe property layouts and enable cached property access. Fast paths
must check the relevant receiver shape and other conditions before using a cached
slot; writes and layout changes must preserve cache validity. Arrays have
separate indexed storage and distinguish dense from holey arrays. Heap headers
expose separate pointers for indexed data and shaped property values, preserving
128-byte slots and direct loads for both. Array shape roots are distinct from
ordinary object roots, so special array properties cannot collide with ordinary
property caches. Array method reads use receiver and holder shape guards rather
than immutable kind-based method caches. Installing an indexed property on
`Array.prototype` or `Object.prototype` permanently switches the heap's arrays
to generic indexed access and iteration; this conservative fallback preserves
inherited elements without traversing prototypes on normal dense accesses.
`Array.prototype` itself always uses generic indexed access so writes cannot
bypass this invalidation.

Typed arrays carry an element kind and require appropriate kind and bounds checks. A region
skips a typed read's bounds check when its key is built from `+`, `-` and constant or
invariant `*` over constants, invariants and counting loop counters: the entry evaluates
the key's interval, checks the low end is non-negative and the high end below the length,
and checks an endpoint is an int32 integer only where integer ranges cannot already prove
it (`specialization/regions/intervals.rs`). Typed stores with such keys become `TypedSet`, which
lowers without exactness and bounds checks. Integer range proofs also keep typed read keys
in integer arithmetic, as for array positions. Heap views
and lowered offsets expose storage to optimized code only while their validity
conditions hold. The slow helpers implement generic behavior when those
conditions are not established. `heap/shape.rs`, `heap/properties.rs`,
`semantic/runtime/` and `jit/helpers/` are the important boundaries.

Fixed-name read caches retain a heap-specific property atom for generic lookup,
including megamorphic sites. Prototype traversal reuses that atom; dictionary
properties and special receiver behavior still use the name. Missing atoms are
retried so later property additions remain visible. Known megamorphic reads call
a dedicated helper without attempting inline-cache lookup or filling.

Observed slot reads use `jit/layout.rs` descriptors that distinguish receiver
storage from related storage. The language-specific lookup supplies the layout
and storage relationship; the shared guard, dispatch and recovery machinery
checks it before loading a slot. A related-storage identity is valid only after
the preceding layout checks establish its lifetime. Layout guards exclude slot
indices so different slots can share the same validation. The site cache handles
own and immediate-prototype reads. The optimizer can also specialize reads
through two prototype links on ordinary shaped objects, guarding both prototypes.
Longer chains use generic lookup. Related reads use conservative alias bases
so writes through another reference invalidate their loads and layout facts.

Generated code cannot rely on Rust's lexical ownership. Operations have
contracts describing borrowed or owned results and operand requirements. The
ownership planner combines those contracts with liveness and proven borrows:
heap values may be rooted by the caller, borrowed from a live receiver, held as
temporaries, or stored in owning frame slots. Slot reuse must release the old
contents, and ownership must transfer correctly across control-flow edges,
returns, helper calls, exceptions and cleanup. A borrowed value must not outlive
the object that keeps it alive or cross an invalidating operation without being
retained. `semantic/borrow.rs`, `semantic/contracts.rs`,
`semantic/ownership.rs`, `semantic/runtime/ownership.rs`, and `jit/session.rs`
show this contract. In particular, helper lowering follows borrow analysis
because it can erase the receiver information that proves a borrow.

Memory effects describe broad reads and writes independently of access details.
`semantic/memory.rs` adds optional JS access information to those locations and
provides the shared conflict query used by load reuse and region analysis.
`semantic/js/memory/` owns receiver and field rules and flow-sensitive freshness;
`Facts` caches the analysis and invalidates it when effects are recomputed.
An access without JS information remains broad. This separation does not add
address-range analysis or change call summaries. Property loads and stores retain
their JS field identity until storage lowering. Borrow analysis uses those access
facts to preserve owning property edges across unrelated writes, checking all
edges in a borrowed receiver chain. Stored values may alias even when the owning
slots are distinct; writes to a potentially aliasing slot still invalidate the
borrow. Unknown calls and unclassified writes remain conservative.

Load reuse forwards an object literal's defines to later reads of the same
property while the literal has not escaped. An own data property shadows the
prototype chain, so only writes into that object can change it; this relies on
the subset having no accessors. Reads of properties the literal does not define
still observe prototype writes. Afterwards, `semantic/js/allocations.rs` removes
literals whose only remaining uses are their own defines, including literals
nested only inside such literals. Literals merged through block parameters,
class instances, and objects that reach guard exits are still allocated;
removing those needs materialization on exits.

Representation selection is separate from semantic type facts and ownership.
Values may be boxed or held in scalar integer, floating-point, boolean or word
representations; operation contracts determine required representations and
boxing/conversion passes bridge boundaries. A representation choice must not
violate the supported coercion and numeric contracts or reference lifetime. See
`semantic/repr.rs`, `semantic/boxing.rs`, and `semantic/contracts.rs`.

## Code generation

The shared graph is finalized with runtime and ownership decisions made before
code generation. Backend consumers need not require every operation to reach
the same abstraction level: AArch64 selection also handles mid-level operations.
Cranelift emission translates the graph to CLIF and uses Cranelift's code generator. The experimental AArch64 backend selects instructions, allocates
registers and emits machine code from the lowered graph; it shares the runtime,
semantic decisions and ownership lowering rather than implementing a second JS
compiler. `jit/finalize/`, `jit/cranelift/`, and `jit/aarch64/` define the
boundary. Backend-specific instruction selection must preserve the shared
operation contracts, ABI and cleanup behavior.

`EngineOptions::backend` selects Cranelift, native, or native-only; the default
is native-only. Native generation is selected on AArch64, while other targets
use Cranelift. Some paths still use Cranelift machinery for signatures, module
management or code without a native graph. Consult `jit/compiler.rs` for the
exact selection and failure behavior rather than assuming all modes provide the
same fallback.

An experimental WGSL/WebGPU loop backend (`jit/naga/`) offloads counted 1D/2D
loop nests over `Float32Array`s. After versioning, `semantic/offload.rs`
outlines a qualifying loop (single preheader and latch, no loop values live
after it) into a standalone kernel graph whose inputs are unboxed using the
host's facts; the host loop is kept behind a launch block that skips it when
the target accepts the call. The outliner is target-agnostic behind the
`Offload` trait. The Naga target lowers speculation side exits and unproven
read bounds to a bail flag: a bailed dispatch discards its results and the CPU
loop runs instead, and a kernel that declines four times in a row stops being
dispatched. It sits behind the `wgsl` (kernel compilation and `--after wgsl`)
and `gpu` (native `wgpu` runtime) Cargo features, only runs with
`JS_JIT_GPU=1` (`JS_JIT_GPU_LOG=1` or `2` for decisions and kernel graphs), and
intentionally computes in `f32`/`i32` rather than `f64`.

## Inspection and validation

The runner displays semantic IR and can report optimization decisions.

```sh
cargo run -p js-runner -- --compile \
  --eval 'function f(a,b){return a*b+1;}'
cargo run -p js-runner -- --compile --filter f --after planner script.js
cargo run -p js-runner -- --compile --filter f --after load-reuse \
  --execute 'main()' script.js
```

Compile mode does not execute source unless `--execute JS` is supplied; its
argument is the code to run after the script loads, so `--execute` must be
followed by that code rather than by another flag. While it runs, feedback
recompilations are printed as `NAME.feedback` and OSR regions as
`NAME.loopblockN.feedback`. `--filter NAME` matches by substring and also
selects compilations that inlined a matching function, since hot code often
ends up inlined into a caller such as the `--execute` wrapper. Compile mode
normally compiles every function eagerly, without the baseline tier or OSR;
add `--tiered` to compile lazily through the normal tiering path instead, so
that the dumps show initial, OSR and feedback compilations as they run. Use
`--after PASS` to inspect a named pipeline boundary (including `--after wgsl`
with the `wgsl` feature), `--diff` to print only per-pass changes, and
`--verbose-ir` for assumption origins; pass names are listed in
`semantic/pipeline.rs`. `JS_JIT_OPT=none`, `baseline`, or `initial` selects an
optimization level; the default is `full`. Useful switches include
`JS_JIT_BACKEND=cranelift|native|native-only`, `JS_JIT_BACKGROUND=0`,
`JS_JIT_PREFETCH=0`, `JS_JIT_INLINE=0`, `JS_JIT_OSR=0`, `JS_JIT_GPU=1`,
`JS_JIT_VERIFY=1`, `JS_JIT_RECOMPILE_LOG=1`, and `JS_JIT_JITDUMP=1` (or `2`
with IR). Defaults and further controls live in `EngineOptions`.

`JS_JIT_PREFETCH=0` (`EngineOptions::prefetch_compile = false`) disables
both eager background unlazification and callee precompilation. Functions are
compiled when first needed; background optimization remains enabled. Prefetch
compilation is enabled by default and requires background compilation.

Run `cargo test --workspace` for compiler or runtime changes. Tests under
`crates/engine/tests/` exercise semantics, ownership, specialization, caches,
continuations and backends. For map-affecting changes, use the release map
command in the workspace README and compare the output hash as well as timing.
The map runner is a useful workload, not a conformance suite.

`JS_JIT_HEAP_STATS=1` enables allocation-site instrumentation in generated code
and prints heap counters to stderr when the engine is dropped. Rows identify
the source file, byte span and helper at construction, with counts for
allocation, zero-reference queuing, cascading queuing during parent disposal,
completed disposal and object-slot reuse. Remaining allocations include pending
disposals and their still-owned children; reporting does not drain the queue.
Drain counters distinguish empty checks, budget work, outgoing edges and heap
edges. Allocations before JIT execution are unattributed. Tags describe the
most recent instrumented JIT operation, so runtime allocations after nested JS
callbacks can inherit the callback's last site. Instrumentation changes timing;
use fixed workloads to compare counts, and disable it for performance results.
