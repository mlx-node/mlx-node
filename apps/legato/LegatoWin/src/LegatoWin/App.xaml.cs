using LegatoCore.Engine;
using LegatoCore.Providers;
using LegatoCore.Store;
using LegatoCore.Voice;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Windows;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;

namespace LegatoWin;

public partial class App : Application
{
    private const string SingleInstanceMutexName = @"Local\ai.mlxnode.legato.win.instance";
    private const string WakeEventName = @"Local\ai.mlxnode.legato.win.wake";

    private Mutex? _instanceMutex;
    private EventWaitHandle? _wakeEvent;
    private CancellationTokenSource? _wakeCts;
    private DeskModel? _deskModel;
    private WindowCenter? _windows;
    private WaysIn? _waysIn;
    private DispatcherQueue? _dispatcher;
    // WinUI 3 exits the process when the last open Window closes; keep one hidden window alive for tray-app lifetime.
    private Window? _keepAliveWindow;

    public App()
    {
        InitializeComponent();
        UnhandledException += OnUnhandledException;
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        var cmdArgs = Environment.GetCommandLineArgs();
        var isDemo = TryGetArgFlag(cmdArgs, "--demo", "-demo", out var demoTarget);
        var startedAtLogin = cmdArgs.Any(a =>
            a.Equals("--started-at-login", StringComparison.OrdinalIgnoreCase)
            || a.Equals("-startedAtLogin", StringComparison.OrdinalIgnoreCase));

        // Enforce single instance in normal mode; signal existing instance to open its window/panel.
        if (!isDemo && !AcquireSingleInstance())
        {
            SignalExistingInstance();
            Exit();
            return;
        }

        _dispatcher = DispatcherQueue.GetForCurrentThread();
        _keepAliveWindow = CreateKeepAliveWindow();
        _windows = new WindowCenter();
        _deskModel = isDemo ? CreateDemoModel() : CreateLiveModel(cmdArgs);
        _waysIn = new WaysIn(_deskModel, _windows, _dispatcher);
        _waysIn.QuitRequested += QuitApp;
        _waysIn.Start();

        if (!isDemo) StartWakeListener();

        if (isDemo)
        {
            _waysIn.ShowDemo(demoTarget);
        }
        else if (!startedAtLogin)
        {
            _waysIn.Open();
        }
    }

    private static DeskModel CreateLiveModel(string[] cmdArgs)
    {
        var store = SettingsStore.Shared();
        var keys = new WindowsCredentialVault();
        var vault = HostVault.Shared(keys);
        var localPortato = new LocalPortato();
        var spellChecker = new WindowsSpellChecker();
        var engine = new LiveWritingEngine(store, keys, vault, localPortato, spellChecker);

        var clipboard = new ClipboardGuard();
        var selection = new WinSelection(clipboard);
        var naturalVoice = new NaturalVoice(keys, store);
        var desk = new DeskParts(
            selection: selection,
            shortcuts: new GlobalHotkeys(),
            screenText: new WinOcr(spellChecker),
            voice: new WinVoiceController(() => store.Settings.Desk.Voice, naturalVoice),
            startup: new StartupService(cmdArgs),
            appList: new AppListService(),
            portato: new PortatoLauncher(localPortato),
            selectionWatcher: new SelectionWatcher(),
            doubleCopyWatcher: new DoubleCopyWatcher(clipboard, selection),
            secrets: keys,
            spellChecker: spellChecker);

        return new DeskModel(store, keys, vault, engine, desk);
    }

    private static DeskModel CreateDemoModel()
    {
        var store = SettingsStore.Memory();
        var keys = new MemorySecretVault();
        var vault = HostVault.Memory(keys);
        var engine = new PreviewWritingEngine();
        var desk = PreviewDeskParts.Create();
        return new DeskModel(store, keys, vault, engine, desk);
    }

    private bool AcquireSingleInstance()
    {
        _instanceMutex = new Mutex(initiallyOwned: true, SingleInstanceMutexName, out var createdNew);
        if (!createdNew)
        {
            _instanceMutex.Dispose();
            _instanceMutex = null;
            return false;
        }
        _wakeEvent = new EventWaitHandle(false, EventResetMode.AutoReset, WakeEventName);
        return true;
    }

    private static void SignalExistingInstance()
    {
        try
        {
            using var existing = EventWaitHandle.OpenExisting(WakeEventName);
            existing.Set();
        }
        catch
        {
            // Existing instance may still be starting or shutting down.
        }
    }

    private void StartWakeListener()
    {
        if (_wakeEvent is null) return;
        _wakeCts = new CancellationTokenSource();
        var token = _wakeCts.Token;
        var handle = _wakeEvent;
        _ = Task.Run(() =>
        {
            WaitHandle[] handles = [handle, token.WaitHandle];
            while (!token.IsCancellationRequested)
            {
                var signaled = WaitHandle.WaitAny(handles);
                if (signaled == 0)
                {
                    _dispatcher?.TryEnqueue(() => _waysIn?.Open());
                }
                else
                {
                    break;
                }
            }
        }, token);
    }

    private void QuitApp()
    {
        if (_windows is not null && !_windows.CanQuit())
            return;

        _wakeCts?.Cancel();
        _wakeCts?.Dispose();
        _wakeEvent?.Dispose();
        _waysIn?.Dispose();
        _windows?.CloseAll();
        _deskModel?.Desk.Dispose();
        try { _keepAliveWindow?.Close(); } catch { }
        _keepAliveWindow = null;
        _instanceMutex?.ReleaseMutex();
        _instanceMutex?.Dispose();
        Exit();
    }

    private static Window CreateKeepAliveWindow()
    {
        var w = new Window { Title = "LegatoHost" };
        var hwnd = WinRT.Interop.WindowNative.GetWindowHandle(w);
        var appWin = Microsoft.UI.Windowing.AppWindow.GetFromWindowId(Microsoft.UI.Win32Interop.GetWindowIdFromWindow(hwnd));
        appWin.IsShownInSwitchers = false;
        appWin.Hide();
        return w;
    }

    private static bool TryGetArgFlag(string[] args, string longName, string shortName, out string? value)
    {
        value = null;
        for (var i = 1; i < args.Length; i++)
        {
            if (args[i].Equals(longName, StringComparison.OrdinalIgnoreCase)
                || args[i].Equals(shortName, StringComparison.OrdinalIgnoreCase))
            {
                if (i + 1 < args.Length && !args[i + 1].StartsWith('-'))
                    value = args[i + 1];
                return true;
            }
        }
        return false;
    }

    private static void OnUnhandledException(object sender, Microsoft.UI.Xaml.UnhandledExceptionEventArgs e)
    {
        // Prevent transient UI/platform errors from crashing the background tray app.
        System.Diagnostics.Debug.WriteLine($"Legato unhandled exception: {e.Exception}");
        e.Handled = true;
    }
}
