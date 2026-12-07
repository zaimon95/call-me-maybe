*This project has been created as part of the 42 curriculum by sla-gran.*

# call me maybe

## Description

**call me maybe** turns a request written in natural language into a
*function call*: the name of a function to run and its arguments, as
strict JSON.

```
"What is the sum of 2 and 3?"
        ↓
{"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

The model is **Qwen3-0.6B**, a very small LLM (0.6 billion
parameters). Asked to "answer in JSON", such a model often forgets a
quote, adds a sentence, or invents a key. Instead of hoping it gets the
format right, this project uses **constrained decoding**: at every
step, the program removes from the model's choices every token that
would break the expected structure. The output is therefore valid by
construction, and the model only has to make the decisions that really
matter: *which function* and *which argument values*.

## Instructions

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
make install    # uv sync: creates .venv from pyproject.toml / uv.lock
make run        # runs on data/input/, writes data/output/function_calls.json
```

Other rules:

| Command | Effect |
|---|---|
| `make run ARGS="--input other.json"` | pass options to the program |
| `make debug` | run under `pdb` |
| `make test` | unit tests (pytest, no model needed) |
| `make check` | run on our edge cases and print an accuracy report |
| `make lint` / `make lint-strict` | flake8 + mypy |
| `make clean` / `make fclean` | remove caches / also `.venv` and outputs |

## Example usage

```bash
uv run python -m src
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

Progress and errors go to stderr; the result is a JSON array:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {"s": "hello"}
  }
]
```

A missing file, invalid JSON or a malformed definition gives a clear
message and exit status 1, never a traceback.

## Algorithm explanation

### 1. Generation, token by token

An LLM never writes text directly. Given the token ids seen so far, it
returns one score (*logit*) per token of its vocabulary (~150k). We
pick a token, append it, and ask again.

### 2. Constrained decoding

Before picking, a **constraint** says which tokens are allowed now.
Every other logit is set to `-inf`, and we take the best remaining one
(`argmax`). The model keeps its judgement, but only inside the space
of valid answers. This loop is `ConstrainedDecoder.generate`
(`src/decoder.py`), and it does not know what it generates: it only
talks to a constraint through four methods (`allowed_mask`, `advance`,
`is_complete`, `value`).

### 3. Forced text and generated text

Most of the JSON is not a decision at all. For `fn_add_numbers(a, b)`:

```
{"name": "              forced     (end of the prompt)
fn_add_numbers"         generated  ChoiceConstraint, ends with '"'
, "parameters": {"a":   forced
 2,                     generated  NumberConstraint, ends with ','
 "b":                   forced
 3}                     generated  NumberConstraint, ends with '}'
```

Keys, colons and braces are appended by the program. The model is only
called for the function name and the argument values
(`src/function_caller.py`). Every value constraint follows the same
contract: it starts right after the `:` (so it may start with a space)
and ends with its terminator (`,` or `}`), which the model writes
itself. A constraint can therefore never stop on an unfinished value.

### 4. The constraints (`src/constraints/`)

Each constraint is a small **state machine** over characters. A token
is allowed if *all* its characters are accepted from the current state.

- **ChoiceConstraint** — one string among a fixed set (function names,
  `true`/`false`). A token is allowed if it keeps the text a prefix of
  one option. Names that are prefixes of each other (`fn_add` /
  `fn_add_numbers`) are made unambiguous by a terminator (`"`).
- **NumberConstraint** — the JSON number grammar
  `[space] [-] digits [. digits] [(e|E) [+|-] digits]`. The terminator
  is only allowed in a complete state (never after `-`, `1.`, `2e`).
  An `integer` parameter closes the `.` and `e` branches.
- **StringConstraint** — `[space] " content " terminator`, with JSON
  escapes (`\"`, `\\`, `\n`...). Raw control characters are refused.
  Tokens mixing several parts (`"Hi`, `",`, `""`) are handled because
  the whole token goes through the state machine.
- **BooleanConstraint** — wraps a ChoiceConstraint between `true` and
  `false`.

### 5. The vocabulary (`src/vocabulary.py`)

Qwen uses byte-level BPE: the vocabulary file stores bytes as printable
characters (`Ġ` = space, `Ċ` = newline). We rebuild GPT-2's byte table,
decode every token once to its real text, and precompute **boolean
numpy masks** (tokens made of number characters, tokens safe inside a
string...). At each step, a constraint combines these arrays instead of
looping over 150k tokens in Python.

## Design decisions

- **Two-phase generation.** The schema of the arguments depends on the
  chosen function, so the name is generated first, then each argument
  in the order of the definition, each one seeing the previous ones.
- **Generic decoder, one constraint per type.** Adding a type means one
  new constraint class and one branch in `_constraint_for`; the decoder
  and the rest of the pipeline do not change.
- **Prompt in Qwen's chat format** (`<|im_start|>` / `<|im_end|>`), with
  an empty `<think></think>` block to disable Qwen3's reasoning mode.
  The prompt helps the model choose well; it never guarantees the
  structure (the constraints do).
- **Pydantic at the boundaries.** Inputs are validated when loaded
  (unknown keys tolerated), the output model forbids extra keys.
- **One error hierarchy** (`src/errors.py`). Every expected failure
  becomes a `CallMeMaybeError`, caught once in `main`.
- **Every prompt gets exactly one answer, in the input order.** If the
  generation of a value fails, the call is completed with neutral
  values of the right type (`0.0`, `0`, `""`, `false`) and a message is
  printed. The output stays schema-valid, and the answers stay aligned
  with the prompts (the moulinette pairs them by position).
- **No `\uXXXX` escapes** in strings: the model can write any Unicode
  character directly. **Tokens that hold half a UTF-8 character** are
  never allowed (they cannot be decoded alone).
- **Numbers that overflow a float** (`1e999`) are refused: `json` would
  write them as `Infinity`, which is not valid JSON.

## Performance analysis

> Measured on: *TODO — machine (CPU/GPU, RAM)*.

| Data set | Function names | Full calls | Total time | Per prompt |
|---|---|---|---|---|
| `data/input` (given examples) | *TODO* | *TODO* | *TODO* | *TODO* |
| `tests/data` (21 edge cases) | *TODO* | *TODO* | *TODO* | *TODO* |

- **Validity:** 100% of the produced calls are valid JSON and match the
  schema, by construction.
- **Speed:** the cost is the forward pass of the model, done once per
  generated token. Three things reduce it: the structure is forced
  instead of generated; when a constraint allows exactly one token,
  the model is not called at all; masks are precomputed so the Python
  work per step is small.
- **Accuracy:** *TODO — which prompts fail and why.*

## Challenges faced

- **Byte-level tokens.** Tokens are bytes, not characters: `Ġhello`
  is `" hello"`, and some tokens hold half of an `é`. Decoding the
  vocabulary correctly was required before any constraint could work.
- **Token boundaries.** One token can close a string and write the
  comma (`",`), or open it and start the content (`"Hi`). Running the
  whole token through a character-level state machine solved it.
- **Ambiguous names.** `fn_add` is a prefix of `fn_add_numbers`:
  solved by generating the closing quote as part of the choice.
- **Speed.** Testing 150k tokens in Python at each step is far too
  slow: solved with precomputed masks and small candidate lists.
- *TODO — add the problems you met yourself.*

## Testing strategy

- **Unit tests** (`make test`, pytest, ~40 tests, no model needed):
  - `tests/test_io_handler.py`: every input error (missing file,
    directory, invalid JSON, wrong shape, unknown type, duplicates) and
    the output file;
  - `tests/test_constraints.py`: each constraint step by step on a tiny
    fake vocabulary encoded like Qwen's (prefixes, `fn_add` vs
    `fn_add_numbers`, `-`, `1.`, `1e+2`, `1e999`, escapes, empty
    strings, raw newlines...).
- **End-to-end edge cases** (`make check`): 21 prompts in `tests/data/`
  (negative and decimal numbers, quotes and backslashes in strings,
  empty string, accents, integers, booleans, similar functions such as
  add/multiply), scored by `tests/check_accuracy.py` (function name and
  full call, with types checked).
- **Static checks:** `make lint` and `make lint-strict` (flake8, mypy).
- **Clean install:** fresh clone → `uv sync` → `make run`, as the
  reviewer does.

## Resources

- [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face — Byte-level BPE tokenization](https://huggingface.co/learn/llm-course/chapter6/5)
- [GPT-2 encoder, `bytes_to_unicode`](https://github.com/openai/gpt-2/blob/master/src/encoder.py)
- [JSON specification (RFC 8259)](https://www.rfc-editor.org/rfc/rfc8259)
- [Outlines](https://github.com/dottxt-ai/outlines) — a library doing
  structured generation (read for ideas, not used)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)

### Use of AI

*TODO — describe it honestly, for example:* an AI assistant (Claude)
was used to discuss the architecture, to explain concepts (byte-level
BPE, state machines, pydantic, mypy), and to generate a large part of
the code (skeleton, decoder, vocabulary, constraints, tests), which I
then read, tested, and can explain line by line. *Adjust to what you
actually did.*