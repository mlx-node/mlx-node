using LegatoCore.Model;

namespace LegatoCore.Shared;

public static class ShortcutWords
{
    public static string Title(this ShortcutName name) => name switch
    {
        ShortcutName.Open => "Open Legato with the selection",
        ShortcutName.ScreenText => "Read text from the screen",
        _ => name.ToString()
    };

    public static string? Problem(KeyShortcut keys, ShortcutName name, Shortcuts shortcuts)
    {
        foreach (var other in new[] { ShortcutName.Open, ShortcutName.ScreenText })
        {
            if (other != name && shortcuts[other] == keys)
                return ShortcutProblem.UsedByLegato(other).Words("");
        }

        // Ctrl alone with a letter is Copy, Paste or Close everywhere, so require another modifier.
        if (keys.Modifiers == (uint)KeyModifiers.Control)
            return "Every app needs keys with Control alone. Add Alt, Shift or Win.";

        return null;
    }

    public static string Words(this ShortcutProblem problem, string keys) => problem.Kind switch
    {
        ShortcutProblemKind.UsedBySystem =>
            $"Windows uses {keys} itself. Pick other keys.",
        ShortcutProblemKind.UsedByLegato =>
            $"“{problem.Other?.Title()}” has these keys already.",
        ShortcutProblemKind.NeedsModifier =>
            "Add Control, Alt or Win. Without one, typing would start it.",
        ShortcutProblemKind.Failed =>
            $"Windows did not take {keys}. Pick other keys.",
        _ => "Pick other keys."
    };

    /// <summary>Keycap labels for rendering, e.g. ["Ctrl", "Alt", "L"].</summary>
    public static List<string> Caps(this KeyShortcut shortcut)
    {
        var caps = new List<string>();
        var mods = (KeyModifiers)shortcut.Modifiers;
        if ((mods & KeyModifiers.Control) != 0) caps.Add("Ctrl");
        if ((mods & KeyModifiers.Alt) != 0) caps.Add("Alt");
        if ((mods & KeyModifiers.Shift) != 0) caps.Add("Shift");
        if ((mods & KeyModifiers.Win) != 0) caps.Add("Win");
        caps.Add(KeyName(shortcut.KeyCode));
        return caps;
    }

    public static string Display(this KeyShortcut shortcut) => string.Join("+", shortcut.Caps());

    public static string Spoken(this KeyShortcut shortcut) =>
        string.Join(' ', shortcut.Caps().Select(c => c switch
        {
            "Ctrl" => "Control",
            "Win" => "Windows",
            _ => c
        }));

    public static string KeyName(uint vk) => vk switch
    {
        >= 0x41 and <= 0x5A => ((char)vk).ToString(),
        >= 0x30 and <= 0x39 => ((char)vk).ToString(),
        >= 0x70 and <= 0x87 => $"F{vk - 0x6F}",
        0x20 => "Space",
        0x0D => "Enter",
        0x09 => "Tab",
        0x1B => "Esc",
        0x08 => "Backspace",
        0x2E => "Delete",
        0x24 => "Home",
        0x23 => "End",
        0x21 => "PgUp",
        0x22 => "PgDn",
        0x25 => "Left",
        0x26 => "Up",
        0x27 => "Right",
        0x28 => "Down",
        0xBA => ";",
        0xBB => "=",
        0xBC => ",",
        0xBD => "-",
        0xBE => ".",
        0xBF => "/",
        0xC0 => "`",
        0xDB => "[",
        0xDC => "\\",
        0xDD => "]",
        0xDE => "'",
        _ => $"Key 0x{vk:X2}"
    };
}
