# Adding a repository task

Pin the upstream Git commit and retain the original notices. Record provenance and the source fingerprint, then provide a complete workspace recipe, instruction, reference patch, partial patch and behavioral checks. Test the repository's actual production APIs. Keep the solution and verifier outside the agent build context.

Run the three Docker controls and the Harbor oracle and nop controls in [the guide](harness/README.md). Review unexpected differences, dependency failures and skipped checks before recording results. Keep the published results small and free of machine-specific paths. Release validation is manual.

## License of Contributions

- **Your contribution is licensed under the repository license.** By opening a PR you agree that your original contribution is licensed under the MIT + NO CLAUDE License (`MITNC-1.0`, see [`LICENSE`](LICENSE)). Contributions merged before the license change stay under the original MIT License recorded in [`NOTICE`](NOTICE).
- **Retain upstream licenses and notices.** Never strip upstream copyright or license notices from third-party repositories or adapted patches. Keep all required notices under `licenses/` and list them in [`LICENSES.md`](LICENSES.md).
