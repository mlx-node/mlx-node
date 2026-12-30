#nullable enable

using LegatoCore.Model;
using Windows.System;

namespace LegatoWin.Panel;

public enum PanelCommandKind
{
    Close,
    Copy,
    Paste,
    Replace,
    Again,
    Stop,
    Larger,
    Smaller,
    NormalSize,
    Pick,
}

/// <summary>
/// Windows-native keyboard command parser for the floating panel.
/// Ported 1:1 from LegatoMac/Panel/Model/PanelKeys.swift with Ctrl replacing Cmd.
/// </summary>
public readonly record struct PanelCommand(PanelCommandKind Kind, int PickIndex = -1)
{
    private const int VkOemPlus = 0xBB;   // '=' / '+'
    private const int VkOemMinus = 0xBD;  // '-' / '_'
    private const int VkOemPeriod = 0xBE; // '.' / '>'

    public static PanelCommand Close { get; } = new(PanelCommandKind.Close);
    public static PanelCommand Copy { get; } = new(PanelCommandKind.Copy);
    public static PanelCommand Paste { get; } = new(PanelCommandKind.Paste);
    public static PanelCommand Replace { get; } = new(PanelCommandKind.Replace);
    public static PanelCommand Again { get; } = new(PanelCommandKind.Again);
    public static PanelCommand Stop { get; } = new(PanelCommandKind.Stop);
    public static PanelCommand Larger { get; } = new(PanelCommandKind.Larger);
    public static PanelCommand Smaller { get; } = new(PanelCommandKind.Smaller);
    public static PanelCommand NormalSize { get; } = new(PanelCommandKind.NormalSize);
    public static PanelCommand Pick(int index) => new(PanelCommandKind.Pick, index);

    /// <summary>
    /// Parses a WinUI <see cref="VirtualKey"/> and held <see cref="KeyModifiers"/> into a panel command,
    /// or returns null if the key should continue to the focused control.
    /// </summary>
    public static PanelCommand? Parse(VirtualKey key, KeyModifiers held)
    {
        KeyModifiers mods = held & (KeyModifiers.Control | KeyModifiers.Alt | KeyModifiers.Shift | KeyModifiers.Win);

        if (key == VirtualKey.Escape && mods == KeyModifiers.None)
        {
            return Close;
        }

        // Only Ctrl or Ctrl+Shift (for shifted punctuation like '+' on US keyboards) are panel shortcuts.
        if (mods != KeyModifiers.Control && mods != (KeyModifiers.Control | KeyModifiers.Shift))
        {
            return null;
        }

        int vk = (int)key;

        // Signs work with Ctrl or Ctrl+Shift.
        switch (vk)
        {
            case VkOemPlus:
            case (int)VirtualKey.Add:
                return Larger;
            case VkOemMinus:
            case (int)VirtualKey.Subtract:
                return Smaller;
            case (int)VirtualKey.Number0:
            case (int)VirtualKey.NumberPad0:
                return NormalSize;
            case VkOemPeriod:
            case (int)VirtualKey.Decimal:
                return Stop;
        }

        if (mods != KeyModifiers.Control)
        {
            return null;
        }

        return key switch
        {
            VirtualKey.C => Copy,
            VirtualKey.V => Paste,
            VirtualKey.R => Replace,
            VirtualKey.T => Again,
            VirtualKey.W or VirtualKey.Q or VirtualKey.H => Close,
            VirtualKey.Number1 or VirtualKey.NumberPad1 => Pick(0),
            VirtualKey.Number2 or VirtualKey.NumberPad2 => Pick(1),
            VirtualKey.Number3 or VirtualKey.NumberPad3 => Pick(2),
            VirtualKey.Number4 or VirtualKey.NumberPad4 => Pick(3),
            VirtualKey.Number5 or VirtualKey.NumberPad5 => Pick(4),
            VirtualKey.Number6 or VirtualKey.NumberPad6 => Pick(5),
            VirtualKey.Number7 or VirtualKey.NumberPad7 => Pick(6),
            VirtualKey.Number8 or VirtualKey.NumberPad8 => Pick(7),
            VirtualKey.Number9 or VirtualKey.NumberPad9 => Pick(8),
            _ => null,
        };
    }
}
