using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text;

namespace LegatoDesk.Native;

// ---------------------------------------------------------------------------
// UI Automation COM Interop (verified against Windows SDK 10.0.26100.0 UIAutomationClient.h)
// ---------------------------------------------------------------------------

internal static class UiaConstants
{
    public const int UIA_ValuePatternId = 10002;
    public const int UIA_TextPatternId = 10014;
    public const int UIA_TextPattern2Id = 10024;

    public const int UIA_ControlTypePropertyId = 30003;
    public const int UIA_IsPasswordPropertyId = 30019;
    public const int UIA_FrameworkIdPropertyId = 30024;

    public const int UIA_IsReadOnlyAttributeId = 40015;

    public const int UIA_ComboBoxControlTypeId = 50003;
    public const int UIA_EditControlTypeId = 50004;
    public const int UIA_DocumentControlTypeId = 50030;

    public static readonly Guid CLSID_CUIAutomation = new("FF48DBA4-60EF-4201-AA87-54103EEF594E");
    public static readonly Guid IID_IUIAutomation = new("30CBE57D-D9D0-452A-AB13-7AC5AC4825EE");
    public static readonly Guid IID_IUIAutomationTextPattern = new("32EBA289-3583-42C9-9C59-3B6D9A1E9B6A");
    public static readonly Guid IID_IUIAutomationValuePattern = new("A94CD8B1-0844-4CD6-9D2D-640537AB39E9");

    public static readonly Guid CLSID_SpellCheckerFactory = new("7AB36653-1796-484B-BDFA-E74F1DB7C1DC");
    public static readonly Guid IID_ISpellCheckerFactory = new("8E018A9D-2415-4677-BF08-794EA61F94BB");
}

internal enum TextPatternRangeEndpoint
{
    Start = 0,
    End = 1
}

internal enum TextUnit
{
    Character = 0,
    Format = 1,
    Word = 2,
    Line = 3,
    Paragraph = 4,
    Page = 5,
    Document = 6
}

internal enum SupportedTextSelection
{
    None = 0,
    Single = 1,
    Multiple = 2
}

[ComImport]
[Guid("FF48DBA4-60EF-4201-AA87-54103EEF594E")]
internal class CUIAutomationClass { }

[ComImport]
[Guid("30CBE57D-D9D0-452A-AB13-7AC5AC4825EE")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IUIAutomation
{
    // Slot 3
    int CompareElements(IUIAutomationElement el1, IUIAutomationElement el2);
    // Slot 4
    int CompareRuntimeIds(
        [MarshalAs(UnmanagedType.SafeArray, SafeArraySubType = VarEnum.VT_I4)] int[] runtimeId1,
        [MarshalAs(UnmanagedType.SafeArray, SafeArraySubType = VarEnum.VT_I4)] int[] runtimeId2);
    // Slot 5
    IUIAutomationElement GetRootElement();
    // Slot 6
    IUIAutomationElement ElementFromHandle(nint hwnd);
    // Slot 7
    IUIAutomationElement ElementFromPoint(Win32.POINT pt);
    // Slot 8
    IUIAutomationElement? GetFocusedElement();
}

[ComImport]
[Guid("D22108AA-8AC5-49A5-837B-37BBB3D7591E")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IUIAutomationElement
{
    // Slot 3
    void SetFocus();
    // Slot 4
    [return: MarshalAs(UnmanagedType.SafeArray, SafeArraySubType = VarEnum.VT_I4)]
    int[]? GetRuntimeId();
    // Slot 5
    nint FindFirst(int scope, nint condition);
    // Slot 6
    nint FindAll(int scope, nint condition);
    // Slot 7
    nint FindFirstBuildCache(int scope, nint condition, nint cacheRequest);
    // Slot 8
    nint FindAllBuildCache(int scope, nint condition, nint cacheRequest);
    // Slot 9
    nint BuildUpdatedCache(nint cacheRequest);
    // Slot 10
    [return: MarshalAs(UnmanagedType.Struct)]
    object? GetCurrentPropertyValue(int propertyId);
    // Slot 11
    [return: MarshalAs(UnmanagedType.Struct)]
    object? GetCurrentPropertyValueEx(int propertyId, int ignoreDefaultValue);
    // Slot 12
    [return: MarshalAs(UnmanagedType.Struct)]
    object? GetCachedPropertyValue(int propertyId);
    // Slot 13
    [return: MarshalAs(UnmanagedType.Struct)]
    object? GetCachedPropertyValueEx(int propertyId, int ignoreDefaultValue);
    // Slot 14
    [return: MarshalAs(UnmanagedType.IUnknown)]
    object? GetCurrentPatternAs(int patternId, in Guid riid);
    // Slot 15
    [return: MarshalAs(UnmanagedType.IUnknown)]
    object? GetCachedPatternAs(int patternId, in Guid riid);
    // Slot 16
    [return: MarshalAs(UnmanagedType.IUnknown)]
    object? GetCurrentPattern(int patternId);
    // Slot 17
    [return: MarshalAs(UnmanagedType.IUnknown)]
    object? GetCachedPattern(int patternId);
    // Slot 18
    IUIAutomationElement? GetCachedParent();
    // Slot 19
    nint GetCachedChildren();
    // Slot 20
    int CurrentProcessId { get; }
    // Slot 21
    int CurrentControlType { get; }
    // Slot 22
    string CurrentLocalizedControlType { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 23
    string CurrentName { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 24
    string CurrentAcceleratorKey { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 25
    string CurrentAccessKey { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 26
    int CurrentHasKeyboardFocus { get; }
    // Slot 27
    int CurrentIsKeyboardFocusable { get; }
    // Slot 28
    int CurrentIsEnabled { get; }
    // Slot 29
    string CurrentAutomationId { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 30
    string CurrentClassName { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 31
    string CurrentHelpText { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 32
    int CurrentCulture { get; }
    // Slot 33
    int CurrentIsControlElement { get; }
    // Slot 34
    int CurrentIsContentElement { get; }
    // Slot 35
    int CurrentIsPassword { get; }
    // Slot 36
    nint CurrentNativeWindowHandle { get; }
    // Slot 37
    string CurrentItemType { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 38
    int CurrentIsOffscreen { get; }
    // Slot 39
    int CurrentOrientation { get; }
    // Slot 40
    string CurrentFrameworkId { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 41
    int CurrentIsRequiredForForm { get; }
    // Slot 42
    string CurrentItemStatus { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 43
    Win32.RECT CurrentBoundingRectangle { get; }
}

[ComImport]
[Guid("32EBA289-3583-42C9-9C59-3B6D9A1E9B6A")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IUIAutomationTextPattern
{
    // Slot 3
    IUIAutomationTextRange RangeFromPoint(Win32.POINT pt);
    // Slot 4
    IUIAutomationTextRange RangeFromChild(IUIAutomationElement child);
    // Slot 5
    IUIAutomationTextRangeArray? GetSelection();
    // Slot 6
    IUIAutomationTextRangeArray? GetVisibleRanges();
    // Slot 7
    IUIAutomationTextRange? DocumentRange { get; }
    // Slot 8
    SupportedTextSelection SupportedTextSelection { get; }
}

[ComImport]
[Guid("CE4AE76A-E717-4C98-81EA-47371D028EB6")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IUIAutomationTextRangeArray
{
    // Slot 3
    int Length { get; }
    // Slot 4
    IUIAutomationTextRange? GetElement(int index);
}

[ComImport]
[Guid("A543CC6A-F4AE-494B-8239-C814481187A8")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IUIAutomationTextRange
{
    // Slot 3
    IUIAutomationTextRange Clone();
    // Slot 4
    int Compare(IUIAutomationTextRange range);
    // Slot 5
    int CompareEndpoints(
        TextPatternRangeEndpoint srcEndPoint,
        IUIAutomationTextRange range,
        TextPatternRangeEndpoint targetEndPoint);
    // Slot 6
    void ExpandToEnclosingUnit(TextUnit textUnit);
    // Slot 7
    IUIAutomationTextRange? FindAttribute(
        int attr,
        [MarshalAs(UnmanagedType.Struct)] object val,
        int backward);
    // Slot 8
    IUIAutomationTextRange? FindText(
        [MarshalAs(UnmanagedType.BStr)] string text,
        int backward,
        int ignoreCase);
    // Slot 9
    [return: MarshalAs(UnmanagedType.Struct)]
    object? GetAttributeValue(int attr);
    // Slot 10
    [return: MarshalAs(UnmanagedType.SafeArray, SafeArraySubType = VarEnum.VT_R8)]
    double[]? GetBoundingRectangles();
    // Slot 11
    IUIAutomationElement? GetEnclosingElement();
    // Slot 12
    [return: MarshalAs(UnmanagedType.BStr)]
    string? GetText(int maxLength);
    // Slot 13
    int Move(TextUnit unit, int count);
    // Slot 14
    int MoveEndpointByUnit(TextPatternRangeEndpoint endpoint, TextUnit unit, int count);
    // Slot 15
    void MoveEndpointByRange(
        TextPatternRangeEndpoint srcEndPoint,
        IUIAutomationTextRange range,
        TextPatternRangeEndpoint targetEndPoint);
    // Slot 16
    void Select();
    // Slot 17
    void AddToSelection();
    // Slot 18
    void RemoveFromSelection();
    // Slot 19
    void ScrollIntoView(int alignToTop);
    // Slot 20
    nint GetChildren();
}

[ComImport]
[Guid("A94CD8B1-0844-4CD6-9D2D-640537AB39E9")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IUIAutomationValuePattern
{
    // Slot 3
    void SetValue([MarshalAs(UnmanagedType.BStr)] string val);
    // Slot 4
    string? CurrentValue { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 5
    int CurrentIsReadOnly { get; }
    // Slot 6
    string? CachedValue { [return: MarshalAs(UnmanagedType.BStr)] get; }
    // Slot 7
    int CachedIsReadOnly { get; }
}

// ---------------------------------------------------------------------------
// Windows Spell Checker COM Interop (verified against spellcheck.h)
// ---------------------------------------------------------------------------

internal enum CorrectiveAction : uint
{
    None = 0,
    GetSuggestions = 1,
    Replace = 2,
    Delete = 3
}

[ComImport]
[Guid("7AB36653-1796-484B-BDFA-E74F1DB7C1DC")]
internal class SpellCheckerFactoryClass { }

[ComImport]
[Guid("8E018A9D-2415-4677-BF08-794EA61F94BB")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface ISpellCheckerFactory
{
    // Slot 3
    IEnumString SupportedLanguages { get; }
    // Slot 4
    int IsSupported([MarshalAs(UnmanagedType.LPWStr)] string languageTag);
    // Slot 5
    ISpellChecker CreateSpellChecker([MarshalAs(UnmanagedType.LPWStr)] string languageTag);
}

[ComImport]
[Guid("B6FD0B71-E2BC-4653-8D05-F197E412770B")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface ISpellChecker
{
    // Slot 3
    string LanguageTag { [return: MarshalAs(UnmanagedType.LPWStr)] get; }
    // Slot 4
    IEnumSpellingError Check([MarshalAs(UnmanagedType.LPWStr)] string text);
    // Slot 5
    IEnumString Suggest([MarshalAs(UnmanagedType.LPWStr)] string word);
    // Slot 6
    void Add([MarshalAs(UnmanagedType.LPWStr)] string word);
    // Slot 7
    void Ignore([MarshalAs(UnmanagedType.LPWStr)] string word);
    // Slot 8
    void AutoCorrect([MarshalAs(UnmanagedType.LPWStr)] string from, [MarshalAs(UnmanagedType.LPWStr)] string to);
    // Slot 9
    byte GetOptionValue([MarshalAs(UnmanagedType.LPWStr)] string optionId);
    // Slot 10
    IEnumString OptionIds { get; }
    // Slot 11
    string Id { [return: MarshalAs(UnmanagedType.LPWStr)] get; }
    // Slot 12
    string LocalizedName { [return: MarshalAs(UnmanagedType.LPWStr)] get; }
    // Slot 13
    uint AddSpellCheckerChanged(nint handler);
    // Slot 14
    void RemoveSpellCheckerChanged(uint eventCookie);
    // Slot 15
    nint GetOptionDescription([MarshalAs(UnmanagedType.LPWStr)] string optionId);
    // Slot 16
    IEnumSpellingError ComprehensiveCheck([MarshalAs(UnmanagedType.LPWStr)] string text);
}

[ComImport]
[Guid("803E3BD4-2828-4410-8290-418D1D73C762")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IEnumSpellingError
{
    // Slot 3: returns S_OK (0) when an error is returned, S_FALSE (1) at end of enumeration
    [PreserveSig]
    int Next(out ISpellingError? value);
}

[ComImport]
[Guid("B7C82D61-FBE8-4B47-9B27-6C0D2E0DE0A3")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface ISpellingError
{
    // Slot 3
    uint StartIndex { get; }
    // Slot 4
    uint Length { get; }
    // Slot 5
    CorrectiveAction CorrectiveAction { get; }
    // Slot 6
    string? Replacement { [return: MarshalAs(UnmanagedType.LPWStr)] get; }
}

// ---------------------------------------------------------------------------
// Shell Link COM Interop (for reading Start Menu .lnk shortcuts cleanly)
// ---------------------------------------------------------------------------

[ComImport]
[Guid("00021401-0000-0000-C000-000000000046")]
internal class ShellLinkClass { }

[ComImport]
[Guid("000214F9-0000-0000-C000-000000000046")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IShellLinkW
{
    void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszFile, int cchMaxPath, nint pfd, uint fFlags);
    void GetIDList(out nint ppidl);
    void SetIDList(nint pidl);
    void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszName, int cchMaxName);
    void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string pszName);
    void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszDir, int cchMaxPath);
    void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string pszDir);
    void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszArgs, int cchMaxPath);
    void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string pszArgs);
    void GetHotkey(out ushort pwHotkey);
    void SetHotkey(ushort wHotkey);
    void GetShowCmd(out int piShowCmd);
    void SetShowCmd(int iShowCmd);
    void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszIconPath, int cchIconPath, out int piIcon);
    void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string pszIconPath, int iIcon);
    void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string pszPathRel, uint dwReserved);
    void Resolve(nint hwnd, uint fFlags);
    void SetPath([MarshalAs(UnmanagedType.LPWStr)] string pszFile);
}

internal static class ComHelpers
{
    public static void SafeRelease(object? comObject)
    {
        if (comObject is not null && Marshal.IsComObject(comObject))
        {
            try { Marshal.ReleaseComObject(comObject); }
            catch { }
        }
    }
}
