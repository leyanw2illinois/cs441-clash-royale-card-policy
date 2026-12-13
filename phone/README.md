# KataCR 手机连接（Windows 11 + WSL2）

把 KataCR 原本依赖 Linux V4L2 的手机视频输入，换成一个可替换的接口，并保留 ADB 点击操作。KataCR 的其他代码不需要改。

## 原版是怎么连手机的

KataCR 只有两处会接触手机，`apply_patch.py` 就是替换这两处：

| 环节 | 原版做法 | 在 WSL2 上的问题 |
|---|---|---|
| 画面 | `scrcpy --v4l2-sink=/dev/video2`，再用 `cv2.VideoCapture(2)` 读取（`sar_daemon.py` 等 5 个文件） | WSL2 默认内核没有 `v4l2loopback`，要自己编译内核才行 |
| 操作 | `tap_screen()` 每次点击都启动一个 `adb shell input tap` 进程，并用**视频帧的尺寸**把相对坐标换算成像素 | 画面一旦被缩放（比如 1080×2400 缩到 576×1280），点击位置就会错 |

## 改成了什么

`katacr/policy/env/phone_io.py`：

- **视频源**：用环境变量 `KATACR_VIDEO` 选择，接口和 `cv2.VideoCapture` 完全一样（`isOpened/read/release`）。

  | 取值 | 用途 |
  |---|---|
  | `scrcpy` 或 `scrcpy:<序列号>` | 实时手机画面。用 scrcpy-server 的 standalone 模式（`raw_stream=true`），通过 adb 转发端口拿到 H.264 流，再用 PyAV 解码。不需要 V4L2，并且只保留最新一帧，避免画面延迟越积越多 |
  | `file:/path.mp4` | 录像文件，逐帧读取（离线处理用） |
  | `file-realtime:/path.mp4` | 录像文件，按真实时间播放。模型处理慢时会跳帧，效果和实时手机一样 |
  | `v4l2:2` | 原版行为（默认值），适用于原生 Linux |

- **点击默认关闭**：`KATACR_CONTROL` 默认是 `none`，只记录动作、不连接控制端。真实控制必须选择 `adb` 或 `wda`，并额外设置 `KATACR_ENABLE_LIVE_TAPS=YES`。未知控制类型会直接报错。
- **ADB 点击**：`ADBController` 会保持一个 `adb shell` 常开，用 `adb shell wm size` 读到的**手机真实分辨率**来换算相对坐标，所以画面缩放不会影响点击位置。`KATACR_TAP_MODE` 可选三种模式：
  - `shell`：默认
  - `spawn`：原版方式，每次点击启动一个进程
  - `dry`：不连手机，只记录点击；即使 `KATACR_CONTROL=wda` 也会强制使用无操作控制器

录像源默认禁止搭配真实控制，避免把录像推理出的动作点到当前真机画面。确需这样做时还必须显式设置 `KATACR_ALLOW_FILE_LIVE_CONTROL=YES`。

## 已经跑过的测试（在云端 Linux 上，没有接真手机）

`python tests/test_phone_io.py`：11 项全部通过。

- **录像源**：逐帧读取，90/90 帧都读到；实时模式下模型每帧耗时 100 ms 时会跳帧，播放时长和真实时间一致。
- **H.264 解码**：用 ffmpeg 生成真实的 H.264 流（576×1280），通过 TCP 发送后解码正确。消费方读得慢时，每次拿到的都是最新帧，最后一帧也能拿到。
- **scrcpy 全流程**：用模拟的 adb 跑通了 push、forward、启动 server、等 server 就绪后重试连接、解码、清理转发这一整套流程，并核对了启动参数里有 `raw_stream=true`、`tunnel_forward=true`、`max_size=1280` 和版本号。scrcpy 版本低于 2.0 时会给出明确报错。
- **点击**：坐标换算正确（中心点 → `input tap 540 1200`），超出屏幕时会被限制在屏幕内，优先使用 Override size；三种点击模式都测过。
- **打补丁**：在 KataCR 最新 commit `36ceb9f` 上运行 `apply_patch.py`，6 个文件改好，全部能编译；再运行一次不会重复修改，并会提示已经没有写死的视频输入。打补丁后的 `tap_screen` 在 576×1280 的画面下，把原版"自动开下一局"那 5 次点击正确发到 1080×2400 的坐标。

**还没验证**：真手机、WSL2 里的 usbipd，以及端到端延迟。需要你在 Windows 电脑上运行下面第 4 步的 `phone_check.py`。

## 部署步骤

### 1. 把手机 USB 接进 WSL（推荐用 usbipd-win）

在 Windows 的**管理员** PowerShell 里运行：

```powershell
winget install usbipd
adb kill-server            # 如果 Windows 上装了 adb，先停掉，避免它占着手机
usbipd list                # 找到手机的 BUSID，例如 2-3
usbipd bind --busid 2-3
usbipd attach --wsl --busid 2-3 --auto-attach   # 保持这个窗口开着；手机重新插拔后会自动再连上
```

### 2. 在 WSL（Ubuntu 24.04）里安装 adb、scrcpy-server 和 PyAV

```bash
sudo apt update && sudo apt install -y adb android-sdk-platform-tools-common ffmpeg
adb devices        # 手机上会弹出 USB 调试授权，选"允许"；看到 device 才算连上
# 如果显示 no permissions，先运行： sudo adb kill-server && sudo adb start-server

# Ubuntu 自带的 scrcpy 是 1.25，太旧（raw_stream 要 ≥2.0）。从 GitHub Releases 下载 linux-x86_64 版：
#   https://github.com/Genymobile/scrcpy/releases  （scrcpy-linux-x86_64-vX.Y.tar.gz）
mkdir -p ~/tools && tar -xzf scrcpy-linux-x86_64-v*.tar.gz -C ~/tools
export KATACR_SCRCPY_SERVER=$(ls ~/tools/scrcpy-linux-x86_64-v*/scrcpy-server)
export KATACR_SCRCPY_VERSION=X.Y        # 必须和下载的版本号一致
pip install av                          # 装在 KataCR 的环境里
```

### 3. 打补丁

```bash
python apply_patch.py ~/katacr          # 会自动备份为 *.orig，可以重复运行
cp phone_check.py tests ~/katacr/ -r    # 可选
```

### 4. 自检（必须先做）

```bash
export KATACR_VIDEO=scrcpy
python phone_check.py --seconds 10            # 检查 adb、分辨率、比例和 fps，并保存一张截图
KATACR_CONTROL=adb KATACR_ENABLE_LIVE_TAPS=YES python phone_check.py --tap 0.5 0.5
KATACR_CONTROL=adb KATACR_ENABLE_LIVE_TAPS=YES python phone_check.py --tap-bench 20
```

需要满足：

- `katacr_ratio_supported` **不能是 null**。KataCR 的分割常数只支持高宽比 2.13、2.16、2.22，比如 1080×2400 是 2.22。如果比例不对，可以试试 `adb shell wm size 1080x2400`，用完后用 `adb shell wm size reset` 恢复。
- `frame_shape_hwc` 应该是 1280×576 左右，这也是 KataCR 训练时用的尺寸。
- `fps` 最好 ≥ 20。

### 5. 运行 KataCR

```bash
export KATACR_VIDEO=scrcpy     # 接实时手机
export KATACR_CONTROL=none     # 默认安全模式：只看画面和推理，不触屏
# 不接手机、用录像测试完整循环：
#   export KATACR_VIDEO=file-realtime:/data/videos/game.mp4 KATACR_CONTROL=none
python katacr/policy/offline/eval.py ...       # 按原项目的命令运行
```

只有在已经人工确认处于 Training Camp、并准备让策略实际下牌时，才在启动进程前设置：

```bash
export KATACR_CONTROL=adb KATACR_ENABLE_LIVE_TAPS=YES
```

这只负责解除输入总闸，不会证明当前对局是训练营；原项目的自动开下一局仍是硬编码坐标，未增加画面验证前不要启用。

## USB 方案不行时的备选

- **adb 走 Wi-Fi**（Android 11 及以上）：在手机"无线调试"里，先运行 `adb pair IP:配对端口`，再运行 `adb connect IP:端口`。不需要 usbipd，但延迟会高一些。
- **用 Windows 上的 adb server**：在 `%UserProfile%\.wslconfig` 里设置 `[wsl2]` 下的 `networkingMode=mirrored`，Windows 上运行 `adb -a nodaemon server start`，WSL 里设置 `export ADB_SERVER_SOCKET=tcp:127.0.0.1:5037`。必须用 mirrored 模式，因为 `adb forward` 打开的端口在 Windows 一侧。

## 已知局限和下一步

- `input tap` 在手机上每次要启动一个 Java 进程，大约 100–300 ms，而每个动作需要点 2 次（先点卡牌，再点位置）。`shell` 模式只省掉了电脑这边启动进程的开销。如果 `--tap-bench` 测出来太慢，下一步可以改用 scrcpy 的 control socket 直接注入触摸，延迟能到 10 ms 以内，但这部分还没写。
- H.264 解析器要等下一帧开始才能输出当前帧，所以有大约 1 帧（30 fps 下约 33 ms）的固定延迟。
