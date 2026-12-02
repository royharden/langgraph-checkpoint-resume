# LangGraph checkpoint resume lab

This independent study uses a synthetic order workflow and a local SQLite ledger to show how LangGraph resumes a checkpoint after an intermediate failure. Reserve and charge append ledger rows. Ship fails before writing, then resumes from the same graph thread. The completed nodes do not run again. Tests cover an in-memory saver, closing and reopening a SQLite saver within one process, isolated thread IDs, and a fresh-run control that repeats the completed writes.

The demo covers same-process resume and a failure before the failed node's write. It uses synthetic data and requires no service or credentials.

## Run the study

Use Python 3.11 or later in an isolated virtual environment. Obtain the public LangGraph source at the commit in [PIN.txt](PIN.txt). The following commands assume the LangGraph checkout is a sibling directory named `langgraph` and that your current directory is this lab.

```text
git -C ../langgraph checkout --detach 6f2df053f4487ce6ea8decc0d7482c8e46e0f132
python -m pip install ../langgraph/libs/checkpoint ../langgraph/libs/prebuilt ../langgraph/libs/sdk-py ../langgraph/libs/langgraph ../langgraph/libs/checkpoint-sqlite pytest
python -m pytest -q
python resume_lab.py
```

The dependency installation may need access to a package index. The tests and demo use local files. The source pin identifies the reference checkout. Distribution versions identify the runtime components and cannot by themselves prove which source commit was installed. The pinned source defines LangGraph 1.2.18, Checkpoint 4.3.1, Checkpoint SQLite 3.1.2, Prebuilt 1.1.1, and SDK 0.4.10.

[LangGraph](https://github.com/langchain-ai/langgraph) is a dependency published by LangChain, Inc. under the [MIT license at the pinned commit](https://github.com/langchain-ai/langgraph/blob/6f2df053f4487ce6ea8decc0d7482c8e46e0f132/LICENSE). This repository uses the public library APIs and distributes the independent lab files.
