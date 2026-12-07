use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use napi::bindgen_prelude::*;
use napi_derive::napi;
use sqlx::SqlitePool;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous};

use mlx_db::response_store::types::StoredResponse;
use mlx_db::response_store::{reader, schema, writer};

use super::types::StoredResponseRecord;

const SQLITE_BUSY_TIMEOUT_MS: u64 = 5_000;

fn is_in_memory_path(path: &str) -> bool {
    path == ":memory:" || path.starts_with("sqlite::memory:") || path.starts_with("file::memory:")
}

#[cfg(unix)]
fn prepare_secure_sqlite_file(path: &str) -> std::io::Result<()> {
    use std::fs::{self, OpenOptions, Permissions};
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};

    if is_in_memory_path(path) || path.starts_with("file:") {
        return Ok(());
    }
    let db_path = Path::new(path);
    if let Some(parent) = db_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)?;
    }
    // Pre-create with 0o600 so there is never a window where the SQLite file is
    // world- or group-readable, then enforce 0o600 on pre-existing files too.
    let _file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .open(db_path)?;
    fs::set_permissions(db_path, Permissions::from_mode(0o600))?;
    Ok(())
}

#[cfg(not(unix))]
fn prepare_secure_sqlite_file(path: &str) -> std::io::Result<()> {
    if is_in_memory_path(path) || path.starts_with("file:") {
        return Ok(());
    }
    if let Some(parent) = Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

#[cfg(unix)]
fn tighten_sqlite_sidecar_permissions(path: &str) {
    use std::fs::{self, Permissions};
    use std::os::unix::fs::PermissionsExt;

    if is_in_memory_path(path) || path.starts_with("file:") {
        return;
    }
    for suffix in ["-wal", "-shm"] {
        let sidecar = format!("{path}{suffix}");
        if Path::new(&sidecar).exists() {
            let _ = fs::set_permissions(&sidecar, Permissions::from_mode(0o600));
        }
    }
}

#[cfg(not(unix))]
fn tighten_sqlite_sidecar_permissions(_path: &str) {}

fn build_connect_options(path: &str) -> std::result::Result<SqliteConnectOptions, sqlx::Error> {
    let base = if is_in_memory_path(path) {
        SqliteConnectOptions::from_str("sqlite::memory:")?
    } else if path.starts_with("sqlite:") || path.starts_with("file:") {
        SqliteConnectOptions::from_str(path)?
    } else {
        SqliteConnectOptions::new().filename(path)
    };
    Ok(base
        .create_if_missing(true)
        .journal_mode(SqliteJournalMode::Wal)
        .synchronous(SqliteSynchronous::Normal)
        .busy_timeout(Duration::from_millis(SQLITE_BUSY_TIMEOUT_MS))
        .foreign_keys(true))
}

/// Response store for OpenAI Responses API persistence.
///
/// Stores responses in SQLite to support `previous_response_id`
/// for multi-turn conversation state.
#[napi]
pub struct ResponseStore {
    pool: SqlitePool,
}

#[napi]
impl ResponseStore {
    /// Open (or create) a response store at the given path.
    #[napi(factory)]
    pub async fn open(path: String) -> Result<Self> {
        prepare_secure_sqlite_file(&path).map_err(|e| {
            Error::new(
                Status::GenericFailure,
                format!("Failed to prepare response store file: {e}"),
            )
        })?;
        let connect_options = build_connect_options(&path).map_err(|e| {
            Error::new(
                Status::GenericFailure,
                format!("Failed to configure response store: {e}"),
            )
        })?;
        let pool = SqlitePoolOptions::new()
            .max_connections(5)
            .connect_with(connect_options)
            .await
            .map_err(|e| {
                Error::new(
                    Status::GenericFailure,
                    format!("Failed to open response store: {}", e),
                )
            })?;

        schema::init_response_schema(&pool).await.map_err(|e| {
            Error::new(
                Status::GenericFailure,
                format!("Failed to init response schema: {}", e),
            )
        })?;

        tighten_sqlite_sidecar_permissions(&path);

        Ok(Self { pool })
    }

    /// Store a response.
    #[napi]
    pub async fn store(&self, response: StoredResponseRecord) -> Result<()> {
        let stored = StoredResponse {
            id: response.id,
            created_at: response.created_at,
            model: response.model,
            status: response.status,
            instructions: response.instructions,
            input_json: response.input_json,
            output_json: response.output_json,
            output_text: response.output_text,
            usage_json: response.usage_json,
            previous_response_id: response.previous_response_id,
            config_json: response.config_json,
            expires_at: response.expires_at,
        };
        writer::store_response(&self.pool, &stored)
            .await
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Ok(())
    }

    /// Get a single response by ID.
    #[napi]
    pub async fn get(&self, id: String) -> Result<Option<StoredResponseRecord>> {
        let response = reader::get_response(&self.pool, &id)
            .await
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Ok(response.map(|r| r.into()))
    }

    /// Get the full conversation chain for a response (oldest first).
    #[napi]
    pub async fn get_chain(&self, id: String) -> Result<Vec<StoredResponseRecord>> {
        let chain = reader::get_response_chain(&self.pool, &id)
            .await
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Ok(chain.into_iter().map(|r| r.into()).collect())
    }

    /// Delete a response by ID. Returns true if a row was deleted.
    #[napi]
    pub async fn delete(&self, id: String) -> Result<bool> {
        writer::delete_response(&self.pool, &id)
            .await
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))
    }

    /// Delete expired responses. Returns the number of rows deleted.
    #[napi]
    pub async fn cleanup_expired(&self) -> Result<u32> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| {
                Error::new(
                    Status::GenericFailure,
                    format!("system clock is set before UNIX_EPOCH: {e}"),
                )
            })?
            .as_secs() as i64;
        writer::cleanup_expired(&self.pool, now)
            .await
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_hardens_sqlite_permissions_and_pragmas() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build runtime");
        rt.block_on(async {
            let unique = format!(
                "mlx-response-store-hardening-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            );
            let dir = std::env::temp_dir().join(unique);
            let db_path = dir.join("responses.db");
            let store = ResponseStore::open(db_path.to_string_lossy().into_owned())
                .await
                .expect("open response store");

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&db_path)
                    .expect("db metadata")
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o600, "SQLite DB file must be mode 0o600");
            }

            let journal_mode: (String,) = sqlx::query_as("PRAGMA journal_mode;")
                .fetch_one(&store.pool)
                .await
                .expect("query journal_mode");
            assert_eq!(journal_mode.0.to_lowercase(), "wal");

            // PRAGMA synchronous=NORMAL reports 1 in SQLite.
            let synchronous: (i64,) = sqlx::query_as("PRAGMA synchronous;")
                .fetch_one(&store.pool)
                .await
                .expect("query synchronous");
            assert_eq!(synchronous.0, 1);

            let busy_timeout: (i64,) = sqlx::query_as("PRAGMA busy_timeout;")
                .fetch_one(&store.pool)
                .await
                .expect("query busy_timeout");
            assert_eq!(busy_timeout.0, 5_000);

            let foreign_keys: (i64,) = sqlx::query_as("PRAGMA foreign_keys;")
                .fetch_one(&store.pool)
                .await
                .expect("query foreign_keys");
            assert_eq!(foreign_keys.0, 1);

            drop(store);
            let _ = std::fs::remove_dir_all(&dir);

            // In-memory store also initializes cleanly without touching disk.
            let mem = ResponseStore::open(":memory:".to_string())
                .await
                .expect("open :memory: response store");
            let fk: (i64,) = sqlx::query_as("PRAGMA foreign_keys;")
                .fetch_one(&mem.pool)
                .await
                .expect("query :memory: foreign_keys");
            assert_eq!(fk.0, 1);
        });
    }
}
