using System.Diagnostics;
using Microsoft.Win32;

namespace LegatoDesk;

/// <summary>
/// Manages launching Legato at Windows sign-in via <c>HKCU\Software\Microsoft\Windows\CurrentVersion\Run</c>.
/// </summary>
public sealed class StartupService : IStartupService
{
    public const string LoginArgument = "--started-at-login";
    private const string RunKeyPath = @"Software\Microsoft\Windows\CurrentVersion\Run";
    private const string StartupApprovedPath = @"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";
    private const string ValueName = "Legato";

    private readonly string? _exePathOverride;

    public bool StartedAtLogin { get; }

    public StartupService(string[]? commandLineArgs = null, string? exePathOverride = null)
    {
        _exePathOverride = exePathOverride;
        var args = commandLineArgs ?? Environment.GetCommandLineArgs();
        StartedAtLogin = args.Any(a => string.Equals(a, LoginArgument, StringComparison.OrdinalIgnoreCase));
    }

    public StartupState GetState()
    {
        try
        {
            using var runKey = Registry.CurrentUser.OpenSubKey(RunKeyPath, writable: false);
            var command = runKey?.GetValue(ValueName) as string;
            if (string.IsNullOrWhiteSpace(command))
                return StartupState.Off;

            // Check whether Windows Task Manager / Settings Startup Apps disabled this entry.
            using var approvedKey = Registry.CurrentUser.OpenSubKey(StartupApprovedPath, writable: false);
            if (approvedKey?.GetValue(ValueName) is byte[] bytes && bytes.Length > 0)
            {
                // Even values (0x02, 0x06) mean enabled; odd values (0x03, 0x07) mean disabled by user.
                if ((bytes[0] & 1) == 1)
                    return StartupState.DisabledByUser;
            }

            return StartupState.On;
        }
        catch
        {
            return StartupState.Off;
        }
    }

    public bool SetEnabled(bool enabled)
    {
        try
        {
            using var runKey = Registry.CurrentUser.OpenSubKey(RunKeyPath, writable: true)
                ?? Registry.CurrentUser.CreateSubKey(RunKeyPath, writable: true);
            if (runKey is null) return false;

            if (enabled)
            {
                var exePath = _exePathOverride ?? Environment.ProcessPath;
                if (string.IsNullOrWhiteSpace(exePath)) return false;

                runKey.SetValue(ValueName, $"\"{exePath}\" {LoginArgument}", RegistryValueKind.String);

                // Clear any prior "disabled" flag if writable, so enabling works immediately.
                try
                {
                    using var approvedKey = Registry.CurrentUser.OpenSubKey(StartupApprovedPath, writable: true);
                    if (approvedKey?.GetValue(ValueName) is byte[] bytes && bytes.Length >= 12 && (bytes[0] & 1) == 1)
                    {
                        var enabledBytes = new byte[bytes.Length];
                        enabledBytes[0] = 0x02;
                        approvedKey.SetValue(ValueName, enabledBytes, RegistryValueKind.Binary);
                    }
                }
                catch
                {
                    // Non-fatal if StartupApproved cannot be modified.
                }

                return true;
            }

            if (runKey.GetValue(ValueName) is not null)
                runKey.DeleteValue(ValueName, throwOnMissingValue: false);
            return true;
        }
        catch
        {
            return false;
        }
    }

    public void OpenStartupSettings()
    {
        try
        {
            Process.Start(new ProcessStartInfo("ms-settings:startupapps") { UseShellExecute = true });
        }
        catch
        {
            // Best-effort launch of Windows Settings.
        }
    }
}
