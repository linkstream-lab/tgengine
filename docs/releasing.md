# Publishing TGEngine

For the first release, a PyPI account owner must create a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) with project name `tgengine`, GitHub owner `linkstream-lab`, repository `tgengine`, workflow filename `release.yml` and environment `pypi`. If the repository moves, update the publisher and repository links before releasing again.

1. Set the distribution version in `tgengine/__init__.py`. For a PEP 440 prerelease use a version such as `0.1.0a1`.
2. Merge the release commit and confirm the Package workflow passed. Install its wheel on a supported CUDA system and run a training preset from outside the checkout. Follow the [GPU acceptance guide](../CONTRIBUTING.md#gpu-acceptance) and record the device, versions and validation result.
3. When publication is approved, enable the **Publish to PyPI** workflow in GitHub Actions, then publish a GitHub Release for that commit using the tag `v<version>`. Include user-facing changes and the hardware and software used for GPU acceptance in the release notes.
4. The release workflow rebuilds and tests the distributions and checks the tag against wheel metadata. The publish job uses GitHub OIDC. Confirm both distributions appear on PyPI, then install the released version in a fresh environment.
