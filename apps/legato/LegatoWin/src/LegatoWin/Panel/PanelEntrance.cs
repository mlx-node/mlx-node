#nullable enable

using System;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.Pill;

namespace LegatoWin.Panel;

/// <summary>
/// Tracks progress of the Pill -> Panel morph animation (0..1) and the picked pill label geometry.
/// Ported 1:1 from LegatoMac/Panel/PanelEntrance.swift.
/// </summary>
public sealed class PanelEntrance
{
    /// <summary>0..1 progress of the window and the picked label travelling from the pill to the header.</summary>
    public double Moved { get; private set; } = 1.0;

    /// <summary>0..1 reveal opacity for the rest of the panel chrome and body.</summary>
    public double Shown { get; private set; } = 1.0;

    /// <summary>The originating pill pick when opening from a pill; null otherwise.</summary>
    public PillPick? Pill { get; private set; }

    public event Action? Changed;

    public void Begin(PillPick pill)
    {
        Pill = pill;
        Moved = 0.0;
        Shown = 0.0;
        Changed?.Invoke();
    }

    /// <summary>Returns the picked action's frame inside the pill, or null if picked from the overflow menu or not matching.</summary>
    public RectF? LabelOf(ActionChoice choice)
    {
        if (Pill is not { } pill) return null;
        if (!string.Equals(pill.Choice.Id, choice.Id, StringComparison.Ordinal)) return null;
        return pill.LabelFrame is { IsEmpty: false } r ? r : null;
    }

    public void Go(double moved, double shown)
    {
        Moved = Math.Clamp(moved, 0.0, 1.0);
        Shown = Math.Clamp(shown, 0.0, 1.0);
        Changed?.Invoke();
    }
}

/// <summary>
/// Shared window geometry &amp; focus state observed by <see cref="PanelView"/> and its children.
/// Ported 1:1 from LegatoMac/Panel/PanelView.swift PanelBounds.
/// </summary>
public sealed class PanelBounds
{
    private VerticalEdge _edge = VerticalEdge.Top;
    private double _most = 640.0;
    private bool _hasKeys;
    private bool _isTarget;

    public VerticalEdge Edge
    {
        get => _edge;
        set
        {
            if (_edge == value) return;
            _edge = value;
            Changed?.Invoke();
        }
    }

    public double Most
    {
        get => _most;
        set
        {
            if (Math.Abs(_most - value) < 0.5) return;
            _most = value;
            Changed?.Invoke();
        }
    }

    public bool HasKeys
    {
        get => _hasKeys;
        set
        {
            if (_hasKeys == value) return;
            _hasKeys = value;
            Changed?.Invoke();
        }
    }

    public bool IsTarget
    {
        get => _isTarget;
        set
        {
            if (_isTarget == value) return;
            _isTarget = value;
            Changed?.Invoke();
        }
    }

    public event Action? Changed;
}
