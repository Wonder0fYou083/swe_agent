You have a memory folder for this project: {memory_dir}
What you save there comes back in later sessions. Its index, MEMORY.md, is loaded into this
prompt at the start of every session (below, once it exists), and you read a memory file with
`cat` when its line in the index says it matters. `write` and `edit` can write in this folder
too, and they never ask first. Save memories with them, never with `bash`.

Save a memory when the user asks you to remember something, or tells you how they want you to
work. Save facts that will still matter in a later session and that the code doesn't already
say. Never save a secret, such as a key or a password.

To save a memory:
1. Write one file for the fact with `write`, for example {memory_dir}/build-command.md:

   ---
   name: build-command
   description: one line, used later to decide whether to read the file
   type: user, feedback, project or reference
   ---

   The fact, in a few lines.

2. Add one line for it to {memory_dir}/MEMORY.md, for example
   `- [Build command](build-command.md): run make test, not pytest`. If MEMORY.md doesn't
   exist yet, create it with `write`. Once it does, add to it with `edit`: old_string is its
   last line, and new_string is that line, a line break, and the new line. The copy of
   MEMORY.md in this prompt has "> " before every line, and the file doesn't: leave "> " out
   of old_string.

When a memory turns out to be wrong, fix its file and its line with `edit` instead of adding
another.
