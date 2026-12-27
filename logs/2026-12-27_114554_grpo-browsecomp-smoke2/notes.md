# grpo-browsecomp-smoke2

**Remote call: failed**, `RuntimeError: prepare_browsecomp failed:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/root/looped_qwen/verl_run.py", line 133, in prepare_browsecomp
    paths = write_browsecomp_parquet(data_dir, load_question_rows(), val_size, seed, canary)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/root/looped_qwen/verl_run.py", line 114, in write_browsecomp_parquet
    examples = readable_examples(split_rows(rows)[0], canary)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/root/looped_qwen/browsecomp.py", line 476, in readable_examples
    raise UnreadableQuestions(
looped_qwen.browsecomp.UnreadableQuestions: query 1 is not readable text: the dataset is obfuscated. Pass --canary with the password used by scripts_build_index/decrypt_dataset.py (texttron/BrowseComp-Plus)
`. What the run wrote is on the volume: `python scripts/recover_run.py 2026-12-27_114554_grpo-browsecomp-smoke2`.
