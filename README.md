# 🌋 Vulkan Starter App

## Lab 4: shadow mapping

The exhibition room contains a central torus, a stone plinth, side sculptures, columns,
and walls. All scene geometry casts real-time shadows from the directional light and
the first spotlight. Each frame builds two 2048 × 2048 depth maps. The main
fragment shader reads them through depth-comparison samplers and uses 3 × 3 PCF for
softer edges. The **Тени** panel controls both lights' shadows, the sun projection
coverage, and depth bias.

On Vulkan 1.3 GPUs, shadow maps use the dynamic rendering path required by the lab.
On Vulkan 1.2 GPUs without `VK_KHR_dynamic_rendering`, the app uses a compatible
depth-only render pass so the same scene can be viewed and adjusted.

For a presentation, press **Tab** to hide or show the settings panel. Select **Ходьба**
in the camera section, then press **F** or right-click the scene to capture the mouse.
Use **WASD** to walk, **Shift** to move faster, and **Esc** to release the mouse. The
camera stays at eye height inside the gallery.
Hold **left mouse button** to fire the gallery blaster. Ammunition is unlimited;
projectiles leave visible impacts on the room and sculptures.
Pass `--walk` to the executable to start directly in the first-person view.
For a shadow demonstration, select **Солнце** or **Прожектор** in the **Тени** panel;
the other lights are temporarily suppressed so the chosen shadow is easy to see.
The same presets can be started with `--sun-demo` or `--spot-demo`.

On Windows, run from the project root after configuring `build-debug`:

```powershell
$vsdevcmd = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat"
cmd /c "call `"$vsdevcmd`" -arch=amd64 && cmake --build build-debug && build-debug\vulkan-starter-app.exe"
```

## Getting started

You need C++ compiler, Vulkan SDK and CMake installed before you can build this project.

This project uses C++20 standard and thus requires either of those compilers:
- GCC 10.X
- Clang 10
- Microsoft Visual Studio 2019

This is officially tested on *Windows* and *GNU/Linux platforms*, no *macOS* support yet.
If you have a working macOS solution of this code, consider submitting a PR so others
can build this example code without a hassle!

<ins>**1. Downloading the repository**</ins>

Start by cloning the repository with `git clone https://github.com/kutkovmax/cg-3.git`

This repository does not contain any submodules, it utilizes CMake's `FetchContent` feature instead.

<ins>**2. Configuring the project**</ins>

Run either one of the CMake lines to download dependencies and configure the project:

```bash
cmake --preset debug       # for GNU/Linux (GCC/Clang)
cmake --preset msvc-debug  # for Windows (Visual Studio 2019)
cmake --preset mingw-debug # for Windows (MinGW)
```

If you wish to build in `release` mode, change `debug` to `release`.

If changes are made (added/removed files), or if you want to regenerate project files, rerun the command above.

<ins>**3. Building**</ins>

To build the project, use the line below. You are most likely using `debug` preset, so
the directory that will eventually contain your build files is named `build-debug`.

Likewise for `release` that directory will be named `build-release`

Run one those commands, depending on which preset you chose:

```bash
cmake --build build-debug --parallel # for debug
cmake --build build-release --parallel # for release
```

### Running

`build-*` directory will contain the executable in one of the subdirectories after successful build.

For `msvc-{debug|release}` builds output subdirectory is set to `Debug` or `Release` respectively.
For other configurations output subdirectory is set to `vulkan-starter-app`.

**Make sure your working directory is set to the project root!**
Project root is where this README file resides. Otherwise, the
code responsible for loading shaders or other resources from files will fail,
because relative paths are used.

### Compiling shaders

`CMakeLists.txt` has a build recipe for compiling shader files
along with an application. Look for a comment in this file to see
how to compile your shaders.
