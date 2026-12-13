from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse

from .new_prism import new_prism
from .types import EmbeddingResult, JointPost, Prism, SCPrism, ThetaPost


def _require_attr(obj: Any, attr: str, obj_name: str) -> Any:
    if not hasattr(obj, attr):
        raise TypeError(f"{obj_name} must provide a '{attr}' attribute")
    return getattr(obj, attr)


def _matrix_from_adata(
    adata: Any, counts_layer: str | None, obj_name: str
) -> np.ndarray | scipy.sparse.spmatrix:
    if counts_layer is None:
        matrix = _require_attr(adata, "X", obj_name)
    else:
        layers = _require_attr(adata, "layers", obj_name)
        if counts_layer not in layers:
            raise KeyError(f"{obj_name}.layers does not contain '{counts_layer}'")
        matrix = layers[counts_layer]

    if scipy.sparse.issparse(matrix):
        # Preserve sparsity: ``new_prism`` collapses sparse references directly
        # and keeps sparse mixtures in CSR so ST-scale slides never densify.
        return scipy.sparse.csr_matrix(matrix).astype(np.float64, copy=False)

    return np.asarray(matrix, dtype=np.float64)


def _axis_names(
    adata: Any, axis_attr: str, fallback_prefix: str, expected_len: int
) -> tuple[str, ...]:
    names = getattr(adata, axis_attr, None)
    if names is None:
        return tuple(f"{fallback_prefix}{i + 1}" for i in range(expected_len))
    values = tuple(str(v) for v in names)
    if len(values) != expected_len:
        raise ValueError(f"{axis_attr} length does not match matrix shape")
    return values


def _obs_column(adata: Any, key: str) -> tuple[str, ...]:
    obs = _require_attr(adata, "obs", "reference_adata")
    if key not in obs:
        raise KeyError(f"reference_adata.obs does not contain '{key}'")
    return tuple(str(v) for v in obs[key])


def _matrix_max(mat: np.ndarray | scipy.sparse.spmatrix) -> float:
    if scipy.sparse.issparse(mat):
        data = np.asarray(mat.data)
        return float(data.max()) if data.size else 0.0
    return float(np.asarray(mat).max(initial=0.0))


def _raw_counts_guard(
    reference: np.ndarray | scipy.sparse.spmatrix,
    mixture: np.ndarray | scipy.sparse.spmatrix,
    counts_layer: str | None,
) -> None:
    if counts_layer is not None:
        return
    ref_max = _matrix_max(reference)
    mix_max = _matrix_max(mixture)
    if ref_max <= 1.0:
        raise ValueError(
            "reference_adata.X appears normalized (max <= 1). "
            "Pass counts_layer=... with raw counts."
        )
    if mix_max <= 1.0:
        raise ValueError(
            "mixture_adata.X appears normalized (max <= 1). Pass counts_layer=... with raw counts."
        )


def new_prism_from_adata(
    reference_adata: Any,
    mixture_adata: Any,
    cell_type_key: str,
    cell_state_key: str | None = None,
    malignant_key: str | None = None,
    counts_layer: str | None = None,
    **kwargs: Any,
) -> Prism:
    """Construct a Prism object from AnnData-like reference and bulk inputs.

    Parameters
    ----------
    reference_adata, mixture_adata:
        AnnData-like objects with ``X``, ``obs``, ``var_names``, and ``obs_names``.
    cell_type_key:
        Column in ``reference_adata.obs`` holding cell type labels.
    cell_state_key:
        Optional column in ``reference_adata.obs`` holding cell state labels.
        Defaults to ``cell_type_key``.
    malignant_key:
        Optional malignant cell type name forwarded to ``new_prism(..., key=...)``.
    counts_layer:
        Layer name containing raw counts. If ``None``, use ``.X``.
    kwargs:
        Forwarded to ``new_prism``.
    """
    reference = _matrix_from_adata(reference_adata, counts_layer, "reference_adata")
    mixture = _matrix_from_adata(mixture_adata, counts_layer, "mixture_adata")
    _raw_counts_guard(reference, mixture, counts_layer)

    ref_gene_names = _axis_names(reference_adata, "var_names", "gene-", reference.shape[1])
    mixture_gene_names = _axis_names(mixture_adata, "var_names", "gene-", mixture.shape[1])
    sample_names = _axis_names(mixture_adata, "obs_names", "sample-", mixture.shape[0])
    cell_type_labels = _obs_column(reference_adata, cell_type_key)
    cell_state_labels = (
        None if cell_state_key is None else _obs_column(reference_adata, cell_state_key)
    )

    return new_prism(
        reference=reference,
        cell_type_labels=cell_type_labels,
        cell_state_labels=cell_state_labels,
        mixture=mixture,
        ref_gene_names=ref_gene_names,
        mixture_gene_names=mixture_gene_names,
        sample_names=sample_names,
        key=malignant_key,
        **kwargs,
    )


def _copy_adata(adata: Any) -> Any:
    if not hasattr(adata, "copy"):
        raise TypeError("adata must provide a copy() method")
    return adata.copy()


def _theta_post(scp_result: SCPrism, which_theta: str) -> ThetaPost:
    if which_theta == "final":
        if scp_result.posterior_theta_f is None:
            raise ValueError(
                "scprism result has no final theta; run_prism(..., update_gibbs=True)."
            )
        return scp_result.posterior_theta_f
    if which_theta == "initial":
        jp = scp_result.posterior_initial_cell_type
        return ThetaPost(
            theta=jp.theta,
            theta_cv=jp.theta_cv,
            sample_names=jp.sample_names,
            cell_names=jp.cell_names,
        )
    raise ValueError("which_theta must be 'final' or 'initial'")


def _z_export(jp: JointPost, scp_result: "SCPrism | None" = None) -> dict[str, pd.DataFrame]:
    Z = jp.Z
    if Z is None and scp_result is not None:
        # Rebuilt rather than stored -- see run_prism.rebuild_cell_type_z.
        from .run_prism import rebuild_cell_type_z

        Z = rebuild_cell_type_z(scp_result)
    if Z is None:
        Z = jp.require_Z()
    return {
        cell_name: pd.DataFrame(
            Z[:, :, k],
            index=jp.sample_names,
            columns=jp.gene_names,
        )
        for k, cell_name in enumerate(jp.cell_names)
    }


def scprism_to_adata(
    scp_result: SCPrism,
    adata: Any,
    which_theta: str = "final",
    embedding_result: EmbeddingResult | None = None,
) -> Any:
    """Attach scprism outputs to an AnnData-like object and return a copy.

    Theta fields are exported from either the final theta-only pass or the
    initial cell-type posterior depending on ``which_theta``. ``Z`` is always
    exported from ``posterior_initial_cell_type``, because the final theta-only
    Gibbs pass does not produce gene-level allocations.
    """
    out = _copy_adata(adata)
    theta_post = _theta_post(scp_result, which_theta)
    joint_post = scp_result.posterior_initial_cell_type

    if not hasattr(out, "obsm"):
        raise TypeError("adata must provide an obsm mapping")
    if not hasattr(out, "uns"):
        raise TypeError("adata must provide an uns mapping")

    out.obsm["scprism_theta"] = pd.DataFrame(
        theta_post.theta,
        index=theta_post.sample_names,
        columns=theta_post.cell_names,
    )
    out.obsm["scprism_theta_cv"] = pd.DataFrame(
        theta_post.theta_cv,
        index=theta_post.sample_names,
        columns=theta_post.cell_names,
    )
    out.uns["scprism_theta_source"] = which_theta
    out.uns["scprism_theta_cell_types"] = list(theta_post.cell_names)
    out.uns["scprism_gene_names"] = list(scp_result.prism.gene_names)
    out.uns["scprism_initial_cell_type_Z"] = _z_export(joint_post, scp_result)
    out.uns["scprism_initial_cell_type_gene_names"] = list(joint_post.gene_names)
    out.uns["scprism_initial_cell_type_cell_types"] = list(joint_post.cell_names)
    if embedding_result is not None:
        out.obsm["scprism_embedding_omega"] = pd.DataFrame(
            embedding_result.omega,
            index=embedding_result.sample_names,
            columns=embedding_result.program_names,
        )
        if embedding_result.omega_cv is not None:
            out.obsm["scprism_embedding_omega_cv"] = pd.DataFrame(
                embedding_result.omega_cv,
                index=embedding_result.sample_names,
                columns=embedding_result.program_names,
            )
        out.uns["scprism_embedding_eta"] = pd.DataFrame(
            embedding_result.eta,
            index=embedding_result.program_names,
            columns=embedding_result.gene_names,
        )
        out.uns["scprism_embedding_eta_prior"] = pd.DataFrame(
            embedding_result.eta_prior,
            index=embedding_result.program_names,
            columns=embedding_result.gene_names,
        )
        out.uns["scprism_embedding_program_names"] = list(embedding_result.program_names)
        out.uns["scprism_embedding_gene_names"] = list(embedding_result.gene_names)
        out.uns["scprism_embedding_env_cell_names"] = list(embedding_result.env_cell_names)
        if embedding_result.elbo is not None:
            out.uns["scprism_embedding_elbo"] = embedding_result.elbo.copy()
    return out
