# Manual release review

1. Compare the proposed instruction with the pinned issue and identify the smallest change that satisfies every scored requirement. Check that the production subtree in task.toml contains that change.
2. Restore the workspace from an empty directory using harness/install_tasks.py and the pinned dataset. Confirm the base revision, source fingerprint and license notices. Keep reference files and validation controls outside the agent image.
3. Read the independent tests. Exercise the submitted public API on representative inputs, boundary conditions and regressions. Document any unscored deliverables in docs/SCOPE.md.
4. Run all three Docker controls. Compare case names and investigate missing checks, import failures, timeouts and native errors. Then run Harbor oracle and nop in separate trials and compare exact rewards.
5. Check that the staged files match the release manifest. Keep machine paths, credentials, installed workspaces and trial logs out of the release.
6. Regenerate the two public SFT replays and inspect the source excerpts and patches. Run `python3 -m unittest -v sft.test_pipeline`. Check the export digest against the recorded adapter run and keep model files local.
7. Recheck the released archive from a new directory. Confirm its checksums, task count and documented restore commands. Review each upstream notice before public distribution.
