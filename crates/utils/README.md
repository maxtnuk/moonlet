# moonlet-utils

Small helpers that several crates of Moonlet share.

| Module | What is in it |
|---|---|
| `json` | the pieces of JSON that the commands print |
| `text` | lists of things as one text |

What belongs here **knows nothing about Moonlet** and is used by at least two crates. Something about a type of Moonlet is a method of that type instead: the name of a line is `Placed::at`, for example. The crate `moonlet` does not use this one.
