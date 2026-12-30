#nullable enable

using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using LegatoCore.Model;
using LegatoCore.Shared;
using Microsoft.UI.Dispatching;

namespace LegatoWin.Windows;

/// <summary>
/// Native Win32 Shell_NotifyIconW (v4) system tray controller mirroring LegatoMac's StatusItem.
/// Left-click toggles the Legato panel anchored to the tray icon; right-click opens a native
/// Win32 context menu; automatically re-registers on Explorer's TaskbarCreated broadcast.
/// </summary>
public sealed class TrayIconController : IDisposable
{
    private const uint WmNull = 0x0000;
    private const uint WmDestroy = 0x0002;
    private const uint WmContextMenu = 0x007B;
    private const uint WmLButtonUp = 0x0202;
    private const uint WmRButtonUp = 0x0205;
    private const uint WmApp = 0x8000;
    private const uint WmTrayIcon = WmApp + 1;

    private const uint NinSelect = 0x0400;
    private const uint NinKeySelect = 0x0401;

    private const uint NimAdd = 0x00000000;
    private const uint NimModify = 0x00000001;
    private const uint NimDelete = 0x00000002;
    private const uint NimSetVersion = 0x00000004;

    private const uint NifMessage = 0x00000001;
    private const uint NifIcon = 0x00000002;
    private const uint NifTip = 0x00000004;
    private const uint NifShowTip = 0x00000080;

    private const uint NotifyIconVersion4 = 4;
    private const uint TrayIconId = 1;

    private const uint ImageIcon = 1;
    private const uint LrLoadFromFile = 0x0010;
    private const int SmCxSmIcon = 49;
    private const int SmCySmIcon = 50;

    private const uint MfString = 0x00000000;
    private const uint MfSeparator = 0x00000800;

    private const uint TpmLeftAlign = 0x0000;
    private const uint TpmBottomAlign = 0x0020;
    private const uint TpmRightButton = 0x0002;
    private const uint TpmReturnCmd = 0x0100;
    private const uint TpmNonotify = 0x0080;

    private const uint WsExToolWindow = 0x00000080;
    private const uint WsExNoActivate = 0x08000000;

    private const uint CmdOpenLegato = 1001;
    private const uint CmdReadScreen = 1002;
    private const uint CmdSettings = 1003;
    private const uint CmdUpdate = 1004;
    private const uint CmdQuit = 1005;

    private readonly DispatcherQueue? _dispatcher;
    private readonly WndProcDelegate _wndProc;
    private readonly string _className;
    private readonly uint _taskbarCreatedMsg;

    private IntPtr _hwnd;
    private IntPtr _hIcon;
    private bool _iconAdded;
    private bool _useV4;
    private bool _isPanelOpen;
    private bool _disposed;
    private long _outsideDismissTick = -1;
    private string _tooltip = "Legato";

    /// <summary>Whether to show the update item in the tray context menu (false unless an updater is configured).</summary>
    public bool ShowUpdateItem { get; set; } = false;

    /// <summary>Optional update state shown in the context menu when non-null and <see cref="ShowUpdateItem"/> is true.</summary>
    public UpdateState? UpdateState { get; set; }

    /// <summary>
    /// Optional explicit update menu item text (e.g. "Check for updates…", "Update available…", "Install update…").
    /// When null, falls back to <see cref="UpdateState"/> if present; if both are null, the update item is omitted.
    /// </summary>
    public string? UpdateMenuTitle { get; set; }

    /// <summary>True while the panel opened from the tray icon is currently open.</summary>
    public bool IsPanelOpen => _isPanelOpen;

    /// <summary>Tooltip text shown on hover over the tray icon (defaults to "Legato").</summary>
    public string Tooltip
    {
        get => _tooltip;
        set
        {
            _tooltip = string.IsNullOrEmpty(value) ? "Legato" : value;
            if (_iconAdded && !_disposed)
            {
                UpdateNotifyIcon();
            }
        }
    }

    /// <summary>Fired on left-click when the panel should open anchored to the tray icon's DIP rect.</summary>
    public event EventHandler<RectF>? OpenAtAnchorRequested;

    /// <summary>Fired on left-click when the panel is already open and should close.</summary>
    public event EventHandler? ClosePanelRequested;

    /// <summary>Fired when "Open Legato" is chosen from the tray context menu.</summary>
    public event EventHandler? OpenRequested;

    /// <summary>Fired when "Read text from the screen" is chosen from the tray context menu.</summary>
    public event EventHandler? ReadScreenRequested;

    /// <summary>Fired when "Settings…" is chosen from the tray context menu.</summary>
    public event EventHandler? SettingsRequested;

    /// <summary>Fired when the optional update item is chosen from the tray context menu.</summary>
    public event EventHandler? UpdateRequested;

    /// <summary>Fired when "Quit Legato" is chosen from the tray context menu.</summary>
    public event EventHandler? QuitRequested;

    public TrayIconController(DispatcherQueue? dispatcher = null)
    {
        _dispatcher = dispatcher ?? DispatcherQueue.GetForCurrentThread();
        _wndProc = WindowProc;
        _className = $"LegatoTrayMessageWindow_{Guid.NewGuid():N}";
        _taskbarCreatedMsg = RegisterWindowMessageW("TaskbarCreated");

        CreateMessageWindow();
        _hIcon = LoadTrayIcon();
        RegisterTrayIcon();
    }

    /// <summary>Marks the panel as closed (mirrors macOS StatusItem.panelClosed).</summary>
    public void PanelClosed() => _isPanelOpen = false;

    /// <summary>Marks the panel as open.</summary>
    public void PanelOpened() => _isPanelOpen = true;

    /// <summary>
    /// Records that the panel was just dismissed by an outside click so a simultaneous tray-icon click
    /// within 300ms consumes the toggle instead of immediately reopening the panel.
    /// </summary>
    public void NotifyPanelDismissedByOutsideClick() =>
        Volatile.Write(ref _outsideDismissTick, Environment.TickCount64);

    /// <summary>
    /// Returns true if the given physical screen coordinate lies inside the tray icon's bounding rect.
    /// </summary>
    public bool IsPhysicalPointInTrayIcon(int physX, int physY)
    {
        if (_disposed || _hwnd == IntPtr.Zero || !_iconAdded)
        {
            return false;
        }

        var id = new NOTIFYICONIDENTIFIER
        {
            cbSize = (uint)Marshal.SizeOf<NOTIFYICONIDENTIFIER>(),
            hWnd = _hwnd,
            uID = TrayIconId,
            guidItem = Guid.Empty,
        };

        int hr = Shell_NotifyIconGetRect(ref id, out RECT rect);
        if (hr != 0 || rect.Right <= rect.Left || rect.Bottom <= rect.Top)
        {
            return false;
        }

        return physX >= rect.Left && physX <= rect.Right &&
               physY >= rect.Top && physY <= rect.Bottom;
    }

    /// <summary>
    /// Returns the tray icon's screen bounding rectangle in DIPs via <c>Shell_NotifyIconGetRect</c>.
    /// Falls back to the current cursor or taskbar corner if the icon is hidden in the overflow flyout.
    /// </summary>
    public RectF GetTrayAnchorDip()
    {
        if (TryGetTrayAnchorDip(out RectF anchor))
        {
            return anchor;
        }

        PointF cursor = DeskPanelWindow.GetCursorPositionDip();
        if (cursor.X > 0 || cursor.Y > 0)
        {
            return new RectF(cursor.X - 12, cursor.Y - 12, 24, 24);
        }

        RectF work = DeskPanelWindow.GetWorkAreaDip();
        return new RectF(work.MaxX - 48, work.MaxY, 24, 24);
    }

    /// <summary>
    /// Attempts to query the exact tray icon bounds via <c>Shell_NotifyIconGetRect</c> and convert them to DIPs.
    /// Returns false when Windows hides the icon inside the overflow tray.
    /// </summary>
    public bool TryGetTrayAnchorDip(out RectF anchor)
    {
        anchor = default;
        if (_disposed || _hwnd == IntPtr.Zero || !_iconAdded)
        {
            return false;
        }

        var id = new NOTIFYICONIDENTIFIER
        {
            cbSize = (uint)Marshal.SizeOf<NOTIFYICONIDENTIFIER>(),
            hWnd = _hwnd,
            uID = TrayIconId,
            guidItem = Guid.Empty,
        };

        int hr = Shell_NotifyIconGetRect(ref id, out RECT rect);
        if (hr != 0 || (rect.Right <= rect.Left && rect.Bottom <= rect.Top))
        {
            return false;
        }

        int midX = (rect.Left + rect.Right) / 2;
        int midY = (rect.Top + rect.Bottom) / 2;
        double scale = DeskPanelWindow.GetMonitorDpiScaleForPhysicalPoint(midX, midY);
        anchor = DeskPanelWindow.PhysicalToDip(rect.Left, rect.Top, rect.Right, rect.Bottom, scale);
        return true;
    }

    private void CreateMessageWindow()
    {
        IntPtr hInstance = GetModuleHandleW(null);
        var wc = new WNDCLASSEXW
        {
            cbSize = (uint)Marshal.SizeOf<WNDCLASSEXW>(),
            lpfnWndProc = Marshal.GetFunctionPointerForDelegate(_wndProc),
            hInstance = hInstance,
            lpszClassName = _className,
        };

        ushort atom = RegisterClassExW(ref wc);
        if (atom == 0)
        {
            throw new InvalidOperationException($"Failed to register tray message window class (error {Marshal.GetLastWin32Error()}).");
        }

        // Hidden top-level window (not HWND_MESSAGE) so it receives Explorer's TaskbarCreated broadcast
        // while staying completely invisible with no taskbar or Alt-Tab presence.
        _hwnd = CreateWindowExW(
            WsExToolWindow | WsExNoActivate,
            _className,
            "LegatoTrayHost",
            0,
            0, 0, 0, 0,
            IntPtr.Zero,
            IntPtr.Zero,
            hInstance,
            IntPtr.Zero);

        if (_hwnd == IntPtr.Zero)
        {
            throw new InvalidOperationException($"Failed to create tray message window (error {Marshal.GetLastWin32Error()}).");
        }
    }

    private void RegisterTrayIcon()
    {
        if (_hwnd == IntPtr.Zero) return;

        NOTIFYICONDATAW data = CreateNotifyIconData(NifMessage | NifIcon | NifTip | NifShowTip);
        _iconAdded = Shell_NotifyIconW(NimAdd, ref data);
        if (_iconAdded)
        {
            data.uTimeoutOrVersion = NotifyIconVersion4;
            _useV4 = Shell_NotifyIconW(NimSetVersion, ref data);
        }
    }

    private void UpdateNotifyIcon()
    {
        if (_hwnd == IntPtr.Zero || !_iconAdded) return;
        NOTIFYICONDATAW data = CreateNotifyIconData(NifIcon | NifTip | NifShowTip);
        Shell_NotifyIconW(NimModify, ref data);
    }

    private NOTIFYICONDATAW CreateNotifyIconData(uint flags) => new()
    {
        cbSize = (uint)Marshal.SizeOf<NOTIFYICONDATAW>(),
        hWnd = _hwnd,
        uID = TrayIconId,
        uFlags = flags,
        uCallbackMessage = WmTrayIcon,
        hIcon = _hIcon,
        szTip = _tooltip.Length > 127 ? _tooltip[..127] : _tooltip,
    };

    private IntPtr WindowProc(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam)
    {
        if (msg == WmTrayIcon)
        {
            uint eventMsg = (uint)(lParam.ToInt64() & 0xFFFF);

            if (_useV4)
            {
                if (eventMsg is NinSelect or NinKeySelect)
                {
                    HandlePrimaryClick();
                    return IntPtr.Zero;
                }
                if (eventMsg == WmContextMenu)
                {
                    ShowContextMenu();
                    return IntPtr.Zero;
                }
            }
            else
            {
                if (eventMsg == WmLButtonUp)
                {
                    HandlePrimaryClick();
                    return IntPtr.Zero;
                }
                if (eventMsg is WmRButtonUp or WmContextMenu)
                {
                    ShowContextMenu();
                    return IntPtr.Zero;
                }
            }
        }
        else if (_taskbarCreatedMsg != 0 && msg == _taskbarCreatedMsg)
        {
            _iconAdded = false;
            RegisterTrayIcon();
            return IntPtr.Zero;
        }
        else if (msg == WmDestroy)
        {
            _iconAdded = false;
        }

        return DefWindowProcW(hWnd, msg, wParam, lParam);
    }

    private void HandlePrimaryClick()
    {
        RectF anchor = GetTrayAnchorDip();
        Dispatch(() =>
        {
            if (_isPanelOpen)
            {
                _isPanelOpen = false;
                ClosePanelRequested?.Invoke(this, EventArgs.Empty);
            }
            else
            {
                long dismissedAt = Volatile.Read(ref _outsideDismissTick);
                if (dismissedAt >= 0 && (Environment.TickCount64 - dismissedAt) <= 300)
                {
                    Volatile.Write(ref _outsideDismissTick, -1);
                    return;
                }
                _isPanelOpen = true;
                OpenAtAnchorRequested?.Invoke(this, anchor);
            }
        });
    }

    private void ShowContextMenu()
    {
        IntPtr hMenu = CreatePopupMenu();
        if (hMenu == IntPtr.Zero) return;

        try
        {
            AppendMenuW(hMenu, MfString, CmdOpenLegato, "Open Legato");
            AppendMenuW(hMenu, MfString, CmdReadScreen, "Read text from the screen");
            AppendMenuW(hMenu, MfSeparator, 0, null);
            AppendMenuW(hMenu, MfString, CmdSettings, "Settings\u2026");

            string? updateTitle = ResolveUpdateTitle();
            if (!string.IsNullOrEmpty(updateTitle))
            {
                AppendMenuW(hMenu, MfString, CmdUpdate, updateTitle);
            }

            AppendMenuW(hMenu, MfSeparator, 0, null);
            AppendMenuW(hMenu, MfString, CmdQuit, "Quit Legato");

            GetCursorPos(out POINT pt);
            SetForegroundWindow(_hwnd);

            uint cmd = TrackPopupMenuEx(
                hMenu,
                TpmLeftAlign | TpmBottomAlign | TpmRightButton | TpmReturnCmd | TpmNonotify,
                pt.X,
                pt.Y,
                _hwnd,
                IntPtr.Zero);

            // Standard Win32 fix (KB135788) so clicking outside dismisses the tray menu cleanly.
            PostMessageW(_hwnd, WmNull, IntPtr.Zero, IntPtr.Zero);

            switch (cmd)
            {
                case CmdOpenLegato:
                    Dispatch(() => OpenRequested?.Invoke(this, EventArgs.Empty));
                    break;
                case CmdReadScreen:
                    Dispatch(() => ReadScreenRequested?.Invoke(this, EventArgs.Empty));
                    break;
                case CmdSettings:
                    Dispatch(() => SettingsRequested?.Invoke(this, EventArgs.Empty));
                    break;
                case CmdUpdate:
                    Dispatch(() => UpdateRequested?.Invoke(this, EventArgs.Empty));
                    break;
                case CmdQuit:
                    Dispatch(() => QuitRequested?.Invoke(this, EventArgs.Empty));
                    break;
            }
        }
        finally
        {
            DestroyMenu(hMenu);
        }
    }

    private string? ResolveUpdateTitle()
    {
        if (!ShowUpdateItem)
        {
            return null;
        }
        if (!string.IsNullOrEmpty(UpdateMenuTitle))
        {
            return UpdateMenuTitle;
        }
        if (UpdateState is { } state)
        {
            return state.Kind switch
            {
                UpdateStateKind.None => "Check for updates\u2026",
                UpdateStateKind.Found => "Update available\u2026",
                UpdateStateKind.Ready => "Install update\u2026",
                _ => state.MenuTitle,
            };
        }
        return null;
    }

    private void Dispatch(Action action)
    {
        if (_disposed) return;
        if (_dispatcher is not null && !_dispatcher.HasThreadAccess)
        {
            _dispatcher.TryEnqueue(() => action());
        }
        else
        {
            action();
        }
    }

    // -------------------------------------------------------------------------
    // Icon Loading & Procedural Legato Mark Fallback
    // -------------------------------------------------------------------------

    private static IntPtr LoadTrayIcon()
    {
        int cx = Math.Max(16, GetSystemMetrics(SmCxSmIcon));
        int cy = Math.Max(16, GetSystemMetrics(SmCySmIcon));

        string iconPath = Path.Combine(AppContext.BaseDirectory, "Assets", "AppIcon.ico");
        if (File.Exists(iconPath))
        {
            IntPtr loaded = LoadImageW(IntPtr.Zero, iconPath, ImageIcon, cx, cy, LrLoadFromFile);
            if (loaded != IntPtr.Zero)
            {
                return loaded;
            }
        }

        return CreateFallbackLegatoIcon(32);
    }

    /// <summary>
    /// Creates a crisp 32x32 ARGB fallback icon drawing Legato's two notes and curved slur
    /// if Assets\AppIcon.ico is missing.
    /// </summary>
    private static unsafe IntPtr CreateFallbackLegatoIcon(int size)
    {
        var bmi = new BITMAPV5HEADER
        {
            bV5Size = (uint)Marshal.SizeOf<BITMAPV5HEADER>(),
            bV5Width = size,
            bV5Height = -size, // top-down DIB
            bV5Planes = 1,
            bV5BitCount = 32,
            bV5Compression = 3, // BI_BITFIELDS
            bV5RedMask = 0x00FF0000,
            bV5GreenMask = 0x0000FF00,
            bV5BlueMask = 0x000000FF,
            bV5AlphaMask = 0xFF000000,
        };

        IntPtr hdc = GetDC(IntPtr.Zero);
        IntPtr colorBmp = CreateDIBSection(hdc, ref bmi, 0, out IntPtr bits, IntPtr.Zero, 0);
        ReleaseDC(IntPtr.Zero, hdc);
        if (colorBmp == IntPtr.Zero || bits == IntPtr.Zero)
        {
            return IntPtr.Zero;
        }

        IntPtr maskBmp = CreateBitmap(size, size, 1, 1, IntPtr.Zero);
        try
        {
            uint* pixels = (uint*)bits;
            double scale = size / 24.0;

            for (int py = 0; py < size; py++)
            {
                double y = (py + 0.5) / scale;
                for (int px = 0; px < size; px++)
                {
                    double x = (px + 0.5) / scale;

                    // Left note at (7, 7.1) r=2.5, right note at (17, 7.1) r=2.5
                    double dLeft = double.Hypot(x - 7.0, y - 7.1) - 2.5;
                    double dRight = double.Hypot(x - 17.0, y - 7.1) - 2.5;

                    // Curved slur from x=2.6..21.4 between y=12.6+curveTop and y=12.6+curveBottom
                    double dSlur = 10.0;
                    if (x >= 2.2 && x <= 21.8)
                    {
                        double u = Math.Clamp((x - 12.0) / 9.4, -1.0, 1.0);
                        double arch = 1.0 - u * u;
                        double yTop = 12.6 + 3.8 * arch;
                        double yBot = 12.6 + 6.4 * arch;
                        if (y >= yTop && y <= yBot) dSlur = -Math.Min(y - yTop, yBot - y);
                        else dSlur = Math.Min(Math.Abs(y - yTop), Math.Abs(y - yBot));
                    }

                    double dist = Math.Min(Math.Min(dLeft, dRight), dSlur);
                    double alpha = Math.Clamp(0.5 - dist * scale * 0.9, 0.0, 1.0);
                    byte a = (byte)Math.Round(alpha * 255.0);
                    // Crisp white-silver glyph for visibility on dark/light Windows 11 taskbars
                    byte c = (byte)Math.Round(0xF2 * alpha);
                    pixels[py * size + px] = ((uint)a << 24) | ((uint)c << 16) | ((uint)c << 8) | c;
                }
            }

            var iconInfo = new ICONINFO
            {
                fIcon = true,
                hbmMask = maskBmp,
                hbmColor = colorBmp,
            };
            return CreateIconIndirect(ref iconInfo);
        }
        finally
        {
            DeleteObject(colorBmp);
            if (maskBmp != IntPtr.Zero) DeleteObject(maskBmp);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_iconAdded && _hwnd != IntPtr.Zero)
        {
            NOTIFYICONDATAW data = CreateNotifyIconData(0);
            Shell_NotifyIconW(NimDelete, ref data);
            _iconAdded = false;
        }

        if (_hIcon != IntPtr.Zero)
        {
            DestroyIcon(_hIcon);
            _hIcon = IntPtr.Zero;
        }

        if (_hwnd != IntPtr.Zero)
        {
            DestroyWindow(_hwnd);
            _hwnd = IntPtr.Zero;
        }

        UnregisterClassW(_className, GetModuleHandleW(null));
        GC.KeepAlive(_wndProc);
    }

    // -------------------------------------------------------------------------
    // P/Invoke declarations
    // -------------------------------------------------------------------------

    private delegate IntPtr WndProcDelegate(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct WNDCLASSEXW
    {
        public uint cbSize;
        public uint style;
        public IntPtr lpfnWndProc;
        public int cbClsExtra;
        public int cbWndExtra;
        public IntPtr hInstance;
        public IntPtr hIcon;
        public IntPtr hCursor;
        public IntPtr hbrBackground;
        public string? lpszMenuName;
        public string lpszClassName;
        public IntPtr hIconSm;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct NOTIFYICONDATAW
    {
        public uint cbSize;
        public IntPtr hWnd;
        public uint uID;
        public uint uFlags;
        public uint uCallbackMessage;
        public IntPtr hIcon;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string szTip;
        public uint dwState;
        public uint dwStateMask;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 256)]
        public string? szInfo;
        public uint uTimeoutOrVersion;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 64)]
        public string? szInfoTitle;
        public uint dwInfoFlags;
        public Guid guidItem;
        public IntPtr hBalloonIcon;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct NOTIFYICONIDENTIFIER
    {
        public uint cbSize;
        public IntPtr hWnd;
        public uint uID;
        public Guid guidItem;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT
    {
        public int X;
        public int Y;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ICONINFO
    {
        [MarshalAs(UnmanagedType.Bool)]
        public bool fIcon;
        public int xHotspot;
        public int yHotspot;
        public IntPtr hbmMask;
        public IntPtr hbmColor;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BITMAPV5HEADER
    {
        public uint bV5Size;
        public int bV5Width;
        public int bV5Height;
        public ushort bV5Planes;
        public ushort bV5BitCount;
        public uint bV5Compression;
        public uint bV5SizeImage;
        public int bV5XPelsPerMeter;
        public int bV5YPelsPerMeter;
        public uint bV5ClrUsed;
        public uint bV5ClrImportant;
        public uint bV5RedMask;
        public uint bV5GreenMask;
        public uint bV5BlueMask;
        public uint bV5AlphaMask;
        public uint bV5CSType;
        public int bV5EndpointsRedX;
        public int bV5EndpointsRedY;
        public int bV5EndpointsRedZ;
        public int bV5EndpointsGreenX;
        public int bV5EndpointsGreenY;
        public int bV5EndpointsGreenZ;
        public int bV5EndpointsBlueX;
        public int bV5EndpointsBlueY;
        public int bV5EndpointsBlueZ;
        public uint bV5GammaRed;
        public uint bV5GammaGreen;
        public uint bV5GammaBlue;
        public uint bV5Intent;
        public uint bV5ProfileData;
        public uint bV5ProfileSize;
        public uint bV5Reserved;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr GetModuleHandleW(string? lpModuleName);

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern ushort RegisterClassExW(ref WNDCLASSEXW lpwcx);

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool UnregisterClassW(string lpClassName, IntPtr hInstance);

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateWindowExW(
        uint dwExStyle, string lpClassName, string lpWindowName, uint dwStyle,
        int x, int y, int nWidth, int nHeight,
        IntPtr hWndParent, IntPtr hMenu, IntPtr hInstance, IntPtr lpParam);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool DestroyWindow(IntPtr hWnd);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr DefWindowProcW(IntPtr hWnd, uint uMsg, IntPtr wParam, IntPtr lParam);

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern uint RegisterWindowMessageW(string lpString);

    [DllImport("shell32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool Shell_NotifyIconW(uint dwMessage, ref NOTIFYICONDATAW lpData);

    [DllImport("shell32.dll")]
    private static extern int Shell_NotifyIconGetRect(ref NOTIFYICONIDENTIFIER identifier, out RECT iconLocation);

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr LoadImageW(
        IntPtr hInst, string name, uint type, int cx, int cy, uint fuLoad);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool DestroyIcon(IntPtr hIcon);

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int nIndex);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern IntPtr CreatePopupMenu();

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool AppendMenuW(IntPtr hMenu, uint uFlags, nuint uIDNewItem, string? lpNewItem);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern uint TrackPopupMenuEx(
        IntPtr hMenu, uint uFlags, int x, int y, IntPtr hwnd, IntPtr lptpm);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool DestroyMenu(IntPtr hMenu);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetForegroundWindow(IntPtr hWnd);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool PostMessageW(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetCursorPos(out POINT lpPoint);

    [DllImport("user32.dll")]
    private static extern IntPtr GetDC(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern int ReleaseDC(IntPtr hWnd, IntPtr hDC);

    [DllImport("gdi32.dll")]
    private static extern IntPtr CreateDIBSection(
        IntPtr hdc, ref BITMAPV5HEADER pbmi, uint usage, out IntPtr ppvBits, IntPtr hSection, uint offset);

    [DllImport("gdi32.dll")]
    private static extern IntPtr CreateBitmap(int nWidth, int nHeight, uint nPlanes, uint nBitCount, IntPtr lpBits);

    [DllImport("gdi32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool DeleteObject(IntPtr ho);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern IntPtr CreateIconIndirect(ref ICONINFO piconinfo);
}
