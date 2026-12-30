using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>How far the person is with an OS permission.</summary>
public enum PermissionState
{
    Needed,
    Waits,
    Allowed
}

public static class PermissionStateExtensions
{
    public static PermissionState FromFlags(bool isAllowed, bool hasAsked) =>
        isAllowed ? PermissionState.Allowed : hasAsked ? PermissionState.Waits : PermissionState.Needed;

    public static string Words(this PermissionState state) => state switch
    {
        PermissionState.Needed => "Not allowed",
        PermissionState.Waits => "Waits for you",
        PermissionState.Allowed => "Allowed",
        _ => ""
    };

    public static Tone ToneOf(this PermissionState state) => state switch
    {
        PermissionState.Needed => Tone.Warning,
        PermissionState.Waits => Tone.Info,
        PermissionState.Allowed => Tone.Success,
        _ => Tone.Neutral
    };
}
