using System.Diagnostics;
using LegatoCore.Providers;
using LegatoDesk.Native;

namespace LegatoDesk;

/// <summary>
/// Locates, queries, and launches the local Portato desktop application on Windows.
/// </summary>
public sealed class PortatoLauncher : IPortatoLauncher
{
    private readonly LocalPortato _localPortato;

    public PortatoLauncher(LocalPortato? localPortato = null)
    {
        _localPortato = localPortato ?? new LocalPortato();
    }

    public PortatoStatus GetStatus()
    {
        var exePath = FindExecutable();
        var endpoint = _localPortato.ReadEndpoint();
        if (endpoint is not null)
            return PortatoStatus.Ready(endpoint.RemoteName, exePath);

        if (IsRunning())
            return PortatoStatus.EngineOff(exePath);

        return exePath is not null
            ? PortatoStatus.Closed(exePath)
            : PortatoStatus.Missing();
    }

    public bool IsRunning()
    {
        try
        {
            return Process.GetProcessesByName("Portato").Length > 0;
        }
        catch
        {
            return false;
        }
    }

    public string? FindExecutable()
    {
        // 1. Check running Portato process first.
        try
        {
            foreach (var proc in Process.GetProcessesByName("Portato"))
            {
                using (proc)
                {
                    var path = Win32.GetProcessExecutablePath(proc.Id);
                    if (!string.IsNullOrWhiteSpace(path) && File.Exists(path))
                        return path;
                }
            }
        }
        catch
        {
            // Ignore process query failures.
        }

        // 2. Standard per-user and MSIX ExecutionAlias installation paths.
        var localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        var programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);

        var candidates = new[]
        {
            Path.Combine(localAppData, "Programs", "Portato", "Portato.exe"),
            Path.Combine(localAppData, "Microsoft", "WindowsApps", "Portato.exe"),
            Path.Combine(programFiles, "Portato", "Portato.exe")
        };

        foreach (var candidate in candidates)
        {
            if (File.Exists(candidate))
                return candidate;
        }

        return null;
    }

    public bool Launch(bool activate = false)
    {
        // If already running, only activate when explicitly requested.
        try
        {
            var running = Process.GetProcessesByName("Portato");
            if (running.Length > 0)
            {
                try
                {
                    if (activate)
                    {
                        foreach (var proc in running)
                        {
                            if (proc.MainWindowHandle != 0)
                            {
                                if (Win32.IsIconic(proc.MainWindowHandle))
                                    Win32.ShowWindow(proc.MainWindowHandle, Win32.SW_RESTORE);
                                Win32.SetForegroundWindow(proc.MainWindowHandle);
                                break;
                            }
                        }
                    }
                    return true;
                }
                finally
                {
                    foreach (var p in running) p.Dispose();
                }
            }
        }
        catch
        {
            // Fall through to launching executable.
        }

        var exePath = FindExecutable();
        if (string.IsNullOrWhiteSpace(exePath))
            return false;

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = exePath,
                UseShellExecute = true,
                WindowStyle = activate ? ProcessWindowStyle.Normal : ProcessWindowStyle.Minimized
            };
            if (!activate)
                psi.Arguments = "--background";

            var started = Process.Start(psi);
            started?.Dispose();
            return true;
        }
        catch
        {
            return false;
        }
    }
}
