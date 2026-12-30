using System.Runtime.InteropServices;
using System.Text;
using LegatoCore.Model;
using LegatoDesk.Native;

namespace LegatoDesk;

/// <summary>
/// Sends synthetic keyboard combinations (Ctrl+C, Ctrl+V) via Win32 <c>SendInput</c>,
/// tagging <c>dwExtraInfo</c> with <see cref="SyntheticMark"/> so Legato's own keyboard hooks ignore them.
/// </summary>
public static class KeyPress
{
    /// <summary>Marker placed in KEYBDINPUT.dwExtraInfo ("legato" in ASCII) so our hooks ignore synthetic events.</summary>
    public const ulong SyntheticMark = 0x6C65_6761_746FUL;

    public static bool IsSynthetic(nuint extraInfo) => (ulong)extraInfo == SyntheticMark;

    public static void SendCopy() => SendCtrlKey(Win32.VK_C);

    public static void SendPaste() => SendCtrlKey(Win32.VK_V);

    /// <summary>
    /// Temporarily releases conflicting held modifiers (Alt, Shift, Win) so shortcut keys held by the user
    /// do not leak into the synthetic Ctrl+<paramref name="virtualKey"/> chord.
    /// </summary>
    public static void SendCtrlKey(ushort virtualKey)
    {
        var inputs = new List<Win32.INPUT>(12);

        // Release any conflicting modifiers currently held down by the user (e.g. Alt from Ctrl+Alt+L).
        ushort[] conflicting =
        [
            Win32.VK_LMENU, Win32.VK_RMENU,
            Win32.VK_LSHIFT, Win32.VK_RSHIFT,
            Win32.VK_LWIN, Win32.VK_RWIN
        ];

        foreach (var mod in conflicting)
        {
            if (Win32.IsKeyDown(mod))
                inputs.Add(CreateKeyInput(mod, keyUp: true));
        }

        var ctrlAlreadyDown = Win32.IsKeyDown(Win32.VK_LCONTROL) || Win32.IsKeyDown(Win32.VK_RCONTROL);
        if (!ctrlAlreadyDown)
            inputs.Add(CreateKeyInput(Win32.VK_LCONTROL, keyUp: false));

        inputs.Add(CreateKeyInput(virtualKey, keyUp: false));
        inputs.Add(CreateKeyInput(virtualKey, keyUp: true));

        if (!ctrlAlreadyDown)
            inputs.Add(CreateKeyInput(Win32.VK_LCONTROL, keyUp: true));

        var arr = inputs.ToArray();
        _ = Win32.SendInput((uint)arr.Length, arr, Marshal.SizeOf<Win32.INPUT>());
    }

    private static Win32.INPUT CreateKeyInput(ushort vk, bool keyUp)
    {
        var scan = (ushort)Win32.MapVirtualKeyW(vk, 0);
        uint flags = keyUp ? Win32.KEYEVENTF_KEYUP : 0;
        if (vk is Win32.VK_RMENU or Win32.VK_RCONTROL or Win32.VK_LWIN or Win32.VK_RWIN)
            flags |= Win32.KEYEVENTF_EXTENDEDKEY;

        return new Win32.INPUT
        {
            Type = Win32.INPUT_KEYBOARD,
            U = new Win32.INPUTUNION
            {
                ki = new Win32.KEYBDINPUT
                {
                    wVk = vk,
                    wScan = scan,
                    dwFlags = flags,
                    time = 0,
                    dwExtraInfo = unchecked((nuint)SyntheticMark)
                }
            }
        };
    }

    /// <summary>Returns true if the virtual key code is F1..F24 (0x70..0x87).</summary>
    public static bool IsFunctionKey(uint virtualKey) => virtualKey is >= 0x70 and <= 0x87;

    /// <summary>Formats a <see cref="KeyShortcut"/> into a human-readable Windows shortcut string (e.g. "Ctrl+Alt+L").</summary>
    public static string FormatShortcut(KeyShortcut shortcut)
    {
        var parts = new List<string>(5);
        var mods = (KeyModifiers)shortcut.Modifiers;
        if (mods.HasFlag(KeyModifiers.Control)) parts.Add("Ctrl");
        if (mods.HasFlag(KeyModifiers.Alt)) parts.Add("Alt");
        if (mods.HasFlag(KeyModifiers.Shift)) parts.Add("Shift");
        if (mods.HasFlag(KeyModifiers.Win)) parts.Add("Win");
        parts.Add(FormatVirtualKey(shortcut.KeyCode));
        return string.Join('+', parts);
    }

    public static string FormatVirtualKey(uint vk)
    {
        if (vk is >= 0x70 and <= 0x87) return $"F{vk - 0x6F}";
        if (vk is >= 0x30 and <= 0x39) return ((char)vk).ToString();
        if (vk is >= 0x41 and <= 0x5A) return ((char)vk).ToString();

        return vk switch
        {
            0x20 => "Space",
            0x0D => "Enter",
            0x09 => "Tab",
            0x08 => "Backspace",
            0x2E => "Delete",
            0x1B => "Esc",
            0x25 => "Left",
            0x26 => "Up",
            0x27 => "Right",
            0x28 => "Down",
            0x24 => "Home",
            0x23 => "End",
            0x21 => "PgUp",
            0x22 => "PgDn",
            0x2D => "Insert",
            _ => LookupKeyChar(vk) ?? $"Key {vk}"
        };
    }

    private static string? LookupKeyChar(uint vk)
    {
        var scan = Win32.MapVirtualKeyW(vk, 0);
        var state = new byte[256];
        var sb = new StringBuilder(8);
        var hkl = Win32.GetKeyboardLayout(0);
        var len = Win32.ToUnicodeEx(vk, scan, state, sb, sb.Capacity, 0, hkl);
        if (len > 0)
        {
            var s = sb.ToString(0, len).Trim();
            if (!string.IsNullOrEmpty(s))
                return s.ToUpperInvariant();
        }
        return null;
    }
}
