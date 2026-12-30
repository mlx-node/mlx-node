using LegatoCore.Model;

namespace LegatoCore.Shared;

public static class ComputerKind
{
    public static string Name(string? kind) => kind switch
    {
        "mac" => "Mac",
        "rtx-spark" => "RTX Spark",
        "dgx-spark" => "DGX Spark",
        "windows" => "Windows PC",
        _ => "Computer"
    };

    public static string Icon(string? kind) => kind == "mac" ? "laptopcomputer" : "desktopcomputer";
}

public static class PairWords
{
    public static string Title(this PairingProblem problem, string name) => problem.Kind switch
    {
        PairingProblemKind.Unreachable => $"Could not reach {name}",
        PairingProblemKind.SharingOff => $"Sharing is off on {name}",
        PairingProblemKind.EngineOnly => $"{name} did not give access",
        PairingProblemKind.Denied => $"{name} declined",
        PairingProblemKind.Expired => $"{name} did not answer in time",
        PairingProblemKind.Busy => $"{name} is pairing with another device",
        PairingProblemKind.CoolDown => $"{name} takes no new request now",
        PairingProblemKind.WrongVerificationCode =>
            $"This code does not match {name}. Do not pair if the code on {name} is different.",
        PairingProblemKind.WrongPin => $"This PIN is not right. Check the PIN on {name}.",
        PairingProblemKind.BadPairingCode => "This is not a pairing code",
        PairingProblemKind.PairingCodeExpired => "This pairing code expired",
        PairingProblemKind.IdentityMismatch => "This is not the computer you asked for",
        PairingProblemKind.Refused => "Could not pair",
        _ => "Could not pair"
    };

    public static string Advice(this PairingProblem problem, string name) => problem.Kind switch
    {
        PairingProblemKind.Unreachable => $"Check that both devices are on the same network, and that Portato runs on {name}.",
        PairingProblemKind.SharingOff => $"On {name}, open Settings › Remote in Portato and turn on sharing.",
        PairingProblemKind.EngineOnly => $"Update Portato on {name}, then pair again.",
        PairingProblemKind.Denied => "Nothing was paired. You can send a new request.",
        PairingProblemKind.Expired => $"Send a new request, then choose Approve on {name}.",
        PairingProblemKind.Busy => $"Finish or cancel that request on {name}, then try again.",
        PairingProblemKind.CoolDown => "There were too many tries. Wait a minute, then try again.",
        PairingProblemKind.WrongVerificationCode or PairingProblemKind.WrongPin => "Send a new request to get a new PIN.",
        PairingProblemKind.BadPairingCode => "Copy it again in Portato on the computer, with Copy pairing code.",
        PairingProblemKind.PairingCodeExpired => "Copy a new one in Portato on the computer.",
        PairingProblemKind.IdentityMismatch => "The device that answered did not prove its identity. Do not pair with it.",
        PairingProblemKind.Refused => problem.Message ?? "Could not pair.",
        _ => "Try again."
    };
}
