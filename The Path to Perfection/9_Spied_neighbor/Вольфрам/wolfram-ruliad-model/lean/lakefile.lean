import Lake
open Lake DSL

package ruliad where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib Ruliad where
  roots := #[`Ruliad]
