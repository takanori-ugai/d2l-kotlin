# Repository Guidelines

## Project Structure

The upstream repository is [deepjavalibrary/d2l-java](https://github.com/deepjavalibrary/d2l-java).
The original repository is [smolix/d2l-neu](https://github.com/smolix/d2l-neu).

This repository adapts *Dive into Deep Learning* to Kotlin and Deep Java Library (DJL). The book lives in `chapter_*/` directories. Jupyter notebooks contain the runnable examples, and the root `index.md` and chapter indexes define navigation. Shared Java helpers and setup notebooks live in `utils/`. Homework lives in `homework/problems/` and `homework/solutions/`. The separate `debug/` Gradle project contains Java reproductions and resources. Build tooling lives in `tools/`, and `binder/` defines the hosted notebook environment. The HTML build fetches shared book assets from S3.

## Build, Test, and Development Commands

- For local notebook runs, use `$HOME/D2J/build/libs/D2J-1.0-SNAPSHOT.jar` as the helper library. The attention, modern convolutional network, recurrent neural network, modern recurrent network, and optimization chapters and the LeNet notebook use the absolute path in `@file:DependsOn` where they need D2J. Update it for a different checkout of D2J. For notebooks that still use a relative dependency, run `cp "$HOME/D2J/build/libs/D2J-1.0-SNAPSHOT.jar" .` from the repository root. Keep the copied JAR out of contributor commits.
- Run `jupyter notebook` from the repository root after installing Jupyter and the Kotlin kernel. Open a chapter notebook and run its cells in order.
- Run `bash test_notebook.sh ndarray.ipynb` for one notebook or `bash test_notebook.sh chapter_preliminaries` for a chapter. The script executes notebooks with nbconvert and saves HTML under `test_output/`.
- Run `bash build_html.sh` for the full book build. It requires d2lbook, AWS access, and external assets, and writes to `_build/html/`.
- Run `cd debug && bash gradlew build` to build and check the Java debug project with JDK 11.

## Coding Style and Naming

Use four spaces for Kotlin indentation and follow nearby cells for DJL imports and setup. Use lower camel case for functions and variables and PascalCase for classes. Prefer lowercase, hyphenated names for new topic notebooks, such as `linear-algebra.ipynb`. In `debug/`, run `bash gradlew formatJava` from that directory to apply Google Java Format in AOSP mode. Gradle’s `check` task verifies formatting.

## Testing Guidelines

Notebook execution is the main integration check. Restart the kernel and execute each changed notebook from the first cell. When changing a shared helper, also run representative notebooks that use it. Use unique notebook basenames for single-file tests because the script searches by filename. The repository defines no coverage threshold.

## Commits and Pull Requests

Use concise, descriptive commit subjects, following recent examples such as “Update DJL dependencies to version 0.28.0-SNAPSHOT.” Check for duplicate PRs and discuss significant changes in an issue first. Keep the diff focused, describe affected chapters, link relevant issues, and report which notebooks you ran. Address CI failures and follow `CONTRIBUTING.md`.
