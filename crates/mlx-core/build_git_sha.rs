/// Validate and normalize a git commit SHA using a plain ASCII hex scanner
/// (lowercase, 7..=40 hex chars; optionally truncate full 40-char SHAs to 12).
fn sanitize_git_sha(raw: &str, truncate_full: bool) -> Option<String> {
    let trimmed = raw.trim();
    if !(7..=40).contains(&trimmed.len()) || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut lower = trimmed.to_ascii_lowercase();
    if truncate_full && lower.len() == 40 {
        lower.truncate(12);
    }
    Some(lower)
}

/// Resolve the build-time git SHA in strict precedence order:
/// 1. Explicit `MLX_BUILD_GIT_SHA` override (kept verbatim length if valid hex)
/// 2. Checked-out `git rev-parse --short=12 HEAD` (wins over `GITHUB_SHA` so
///    tag-checkout release workflows record the checked-out commit rather than
///    the dispatch branch)
/// 3. Fallback `GITHUB_SHA` only when `.git` / `git` resolution yields `None`
fn resolve_git_sha(
    explicit_env: Option<&str>,
    checkout_head: Option<&str>,
    github_sha: Option<&str>,
) -> Option<String> {
    explicit_env
        .and_then(|v| sanitize_git_sha(v, false))
        .or_else(|| checkout_head.and_then(|v| sanitize_git_sha(v, true)))
        .or_else(|| github_sha.and_then(|v| sanitize_git_sha(v, true)))
}
