//! Declarative TOML data schema, loader, validation, and hot-reload support.
//! Zero physics or graphics dependencies.

mod blueprints;
pub mod schema;
pub mod catalog;

pub use catalog::{CatalogError, GameCatalog};
pub use schema::*;
