using LegatoCore.Model;
using LegatoCore.Shared;

namespace LegatoWin.AppState;

/// <summary>The action that the person is editing in Settings. Nothing counts before Save.</summary>
public sealed class ActionDraft
{
    private WritingAction? _action;
    private WritingAction? _start;
    private bool _asks;
    private Action? _pendingClose;

    public event Action? Changed;

    public WritingAction? Action
    {
        get => _action;
        set
        {
            _action = value;
            if (value is null) _start = null;
            Changed?.Invoke();
        }
    }

    public WritingAction? Start => _start;

    public bool Asks
    {
        get => _asks;
        set
        {
            if (_asks == value) return;
            _asks = value;
            Changed?.Invoke();
        }
    }

    public bool IsChanged => _action is not null && !Equals(_action, _start);

    public void Open(WritingAction action)
    {
        _start = action;
        _action = action;
        _asks = false;
        Changed?.Invoke();
    }

    /// <summary>A template starts unsaved so leaving asks; an empty new action has nothing to lose.</summary>
    public void Begin(WritingAction action)
    {
        _start = new WritingAction(
            Id: action.Id,
            Name: "",
            Symbol: action.Symbol,
            Instruction: "",
            Keyword: action.Keyword,
            Result: action.Result,
            IsOn: action.IsOn);
        _action = action;
        _asks = false;
        Changed?.Invoke();
    }

    public bool Leave(Action? thenClose = null)
    {
        if (!IsChanged)
        {
            _action = null;
            _start = null;
            _asks = false;
            Changed?.Invoke();
            return true;
        }
        _pendingClose = thenClose;
        _asks = true;
        Changed?.Invoke();
        return false;
    }

    public void Save(DeskModel app)
    {
        if (_action is null || !_action.IsWhole) return;
        app.Store.Update(s => s.SaveAction(_action));
        Discard();
    }

    public void Discard()
    {
        var close = _pendingClose;
        _pendingClose = null;
        _action = null;
        _start = null;
        _asks = false;
        Changed?.Invoke();
        close?.Invoke();
    }

    public void Stay()
    {
        _pendingClose = null;
        _asks = false;
        Changed?.Invoke();
    }
}
