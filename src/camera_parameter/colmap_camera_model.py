from __future__ import annotations

from enum import Enum

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from .camera_model import CameraModel
from .camera_models import (
    DivisionCameraModel,
    EquirectangularCameraModel,
    FieldOfViewCameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    RadialTangentialCameraModel,
    RadTanThinPrismFisheyeCameraModel,
    ThinPrismFisheyeCameraModel,
    UnifiedCameraModel,
)

_SHARED_FOCAL_LENGTH = "f"
_RELATIVE_TOLERANCE = 1e-9
_ABSOLUTE_TOLERANCE = 1e-12


class ColmapCameraModel(Enum):
    """
    COLMAP's camera models, each expressed by one of this package's camera models.

    COLMAP places the pixel origin at the corner of the top-left pixel. Its
    parameters are converted from and to the corresponding camera model: a shared
    focal length ``f`` becomes ``fx = fy = f``, and parameters COLMAP lacks are zero.
    Conversion to COLMAP requires the model to fit exactly.

    Attributes
    ----------
    SIMPLE_PINHOLE, PINHOLE, SKEWED_PINHOLE : str
        ``PinholeCameraModel``.
    SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV : str
        ``RadialTangentialCameraModel``.
    OPENCV_FISHEYE, SIMPLE_RADIAL_FISHEYE, RADIAL_FISHEYE, SIMPLE_FISHEYE, FISHEYE : str
        ``KannalaBrandtCameraModel``.
    FOV : str
        ``FieldOfViewCameraModel``.
    THIN_PRISM_FISHEYE : str
        ``ThinPrismFisheyeCameraModel``.
    RAD_TAN_THIN_PRISM_FISHEYE : str
        ``RadTanThinPrismFisheyeCameraModel``.
    SIMPLE_DIVISION, DIVISION : str
        ``DivisionCameraModel``.
    EUCM : str
        ``UnifiedCameraModel``.
    EQUIRECTANGULAR : str
        ``EquirectangularCameraModel``.

    Examples
    --------
    >>> colmap_model = ColmapCameraModel.from_model_id(4)
    >>> model = colmap_model.camera_model([500.0, 500.0, 320.0, 240.0, -0.1, 0.01, 0.0, 0.0], [640, 480])
    """

    SIMPLE_PINHOLE = "SIMPLE_PINHOLE"
    PINHOLE = "PINHOLE"
    SIMPLE_RADIAL = "SIMPLE_RADIAL"
    RADIAL = "RADIAL"
    OPENCV = "OPENCV"
    OPENCV_FISHEYE = "OPENCV_FISHEYE"
    FULL_OPENCV = "FULL_OPENCV"
    FOV = "FOV"
    SIMPLE_RADIAL_FISHEYE = "SIMPLE_RADIAL_FISHEYE"
    RADIAL_FISHEYE = "RADIAL_FISHEYE"
    THIN_PRISM_FISHEYE = "THIN_PRISM_FISHEYE"
    RAD_TAN_THIN_PRISM_FISHEYE = "RAD_TAN_THIN_PRISM_FISHEYE"
    SIMPLE_DIVISION = "SIMPLE_DIVISION"
    DIVISION = "DIVISION"
    SIMPLE_FISHEYE = "SIMPLE_FISHEYE"
    FISHEYE = "FISHEYE"
    EUCM = "EUCM"
    EQUIRECTANGULAR = "EQUIRECTANGULAR"
    SKEWED_PINHOLE = "SKEWED_PINHOLE"

    @classmethod
    def from_model_id(cls, model_id: int) -> ColmapCameraModel:
        """
        Return the model with COLMAP's numeric identifier.

        Parameters
        ----------
        model_id : int
            Identifier stored in COLMAP's binary files.

        Raises
        ------
        ValueError
            If no model has the identifier.
        """
        for model in cls:
            if model.model_id == model_id:
                return model
        raise ValueError(f"Unknown COLMAP camera model id: {model_id}.")

    @property
    def model_id(self) -> int:
        """Return COLMAP's numeric identifier of the model."""
        match self:
            case ColmapCameraModel.SIMPLE_PINHOLE:
                return 0
            case ColmapCameraModel.PINHOLE:
                return 1
            case ColmapCameraModel.SIMPLE_RADIAL:
                return 2
            case ColmapCameraModel.RADIAL:
                return 3
            case ColmapCameraModel.OPENCV:
                return 4
            case ColmapCameraModel.OPENCV_FISHEYE:
                return 5
            case ColmapCameraModel.FULL_OPENCV:
                return 6
            case ColmapCameraModel.FOV:
                return 7
            case ColmapCameraModel.SIMPLE_RADIAL_FISHEYE:
                return 8
            case ColmapCameraModel.RADIAL_FISHEYE:
                return 9
            case ColmapCameraModel.THIN_PRISM_FISHEYE:
                return 10
            case ColmapCameraModel.RAD_TAN_THIN_PRISM_FISHEYE:
                return 11
            case ColmapCameraModel.SIMPLE_DIVISION:
                return 12
            case ColmapCameraModel.DIVISION:
                return 13
            case ColmapCameraModel.SIMPLE_FISHEYE:
                return 14
            case ColmapCameraModel.FISHEYE:
                return 15
            case ColmapCameraModel.EUCM:
                return 16
            case ColmapCameraModel.EQUIRECTANGULAR:
                return 17
            case ColmapCameraModel.SKEWED_PINHOLE:
                return 18

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return the names of COLMAP's parameters in its order."""
        if self is ColmapCameraModel.EQUIRECTANGULAR:
            return ("w", "h")
        return tuple(self._name_mapping)

    @property
    def camera_model_type(self) -> type[CameraModel]:
        """Return the camera model class that expresses this model."""
        match self:
            case (
                ColmapCameraModel.SIMPLE_PINHOLE
                | ColmapCameraModel.PINHOLE
                | ColmapCameraModel.SKEWED_PINHOLE
            ):
                return PinholeCameraModel
            case (
                ColmapCameraModel.SIMPLE_RADIAL
                | ColmapCameraModel.RADIAL
                | ColmapCameraModel.OPENCV
                | ColmapCameraModel.FULL_OPENCV
            ):
                return RadialTangentialCameraModel
            case (
                ColmapCameraModel.OPENCV_FISHEYE
                | ColmapCameraModel.SIMPLE_RADIAL_FISHEYE
                | ColmapCameraModel.RADIAL_FISHEYE
                | ColmapCameraModel.SIMPLE_FISHEYE
                | ColmapCameraModel.FISHEYE
            ):
                return KannalaBrandtCameraModel
            case ColmapCameraModel.FOV:
                return FieldOfViewCameraModel
            case ColmapCameraModel.THIN_PRISM_FISHEYE:
                return ThinPrismFisheyeCameraModel
            case ColmapCameraModel.RAD_TAN_THIN_PRISM_FISHEYE:
                return RadTanThinPrismFisheyeCameraModel
            case ColmapCameraModel.SIMPLE_DIVISION | ColmapCameraModel.DIVISION:
                return DivisionCameraModel
            case ColmapCameraModel.EUCM:
                return UnifiedCameraModel
            case ColmapCameraModel.EQUIRECTANGULAR:
                return EquirectangularCameraModel

    def camera_model(
        self, parameters: npt.ArrayLike, image_size: npt.ArrayLike
    ) -> CameraModel:
        """
        Create the camera model of COLMAP parameters, with the pixel origin at the corner.

        Parameters
        ----------
        parameters : array_like
            Parameters in COLMAP's order, with shape (..., P).
        image_size : array_like
            Width and height with shape (..., 2). Only EQUIRECTANGULAR uses it, to
            check that its parameters match the image.

        Raises
        ------
        ValueError
            If the parameters have the wrong length or invalid values.
        """
        array = np.asarray(parameters, dtype=np.float64)
        names = self.parameter_names
        if array.ndim == 0 or array.shape[-1] != len(names):
            raise ValueError(
                f"Invalid parameters for {self.value}: must have shape (..., {len(names)}) for "
                + f"{', '.join(names)}, got shape {array.shape}."
            )
        if self is ColmapCameraModel.EQUIRECTANGULAR:
            if not np.array_equal(array, np.asarray(image_size, dtype=np.float64)):
                raise ValueError(
                    "Invalid parameters for EQUIRECTANGULAR: must equal the image size."
                )
            return EquirectangularCameraModel.from_image_size(
                width=array[..., 0], height=array[..., 1]
            )
        values: dict[str, npt.ArrayLike] = dict.fromkeys(
            self.camera_model_type.parameter_names(), 0.0
        )
        for index, (colmap_name, name) in enumerate(self._name_mapping.items()):
            if colmap_name == _SHARED_FOCAL_LENGTH:
                values["fx"] = array[..., index]
                values["fy"] = array[..., index]
            else:
                values[name] = array[..., index]
        return self.camera_model_type.from_named_parameters(values)

    def parameters_of(
        self, camera_model: CameraModel, image_size: npt.ArrayLike
    ) -> FloatArray:
        """
        Return the COLMAP parameters of a camera model whose pixel origin is the corner.

        Parameters
        ----------
        camera_model : CameraModel
            Model to convert.
        image_size : array_like
            Width and height with shape (..., 2); EQUIRECTANGULAR stores them.

        Returns
        -------
        FloatArray
            Parameters in COLMAP's order, with shape (..., P).

        Raises
        ------
        ValueError
            If the model is not of ``camera_model_type``, or uses a parameter this
            COLMAP model lacks, such as distinct focal lengths for a shared one.
        """
        if not isinstance(camera_model, self.camera_model_type):
            raise ValueError(
                f"Cannot express {type(camera_model).__name__} as COLMAP {self.value}; "
                + f"use {self.camera_model_type.__name__}."
            )
        if self is ColmapCameraModel.EQUIRECTANGULAR:
            size = np.broadcast_to(
                np.asarray(image_size, dtype=np.float64),
                (*camera_model.leading_shape, 2),
            )
            expected = EquirectangularCameraModel.from_image_size(
                width=size[..., 0], height=size[..., 1]
            )
            self._require_close(
                camera_model.parameters,
                expected.parameters,
                "a full panorama of the image",
            )
            return np.array(size)
        mapped_names = set(self._name_mapping.values())
        for name in camera_model.parameter_names():
            if name not in mapped_names and name not in ("fx", "fy"):
                self._require_close(camera_model.parameter(name), 0.0, f"{name} = 0")
        columns: list[FloatArray] = []
        for colmap_name, name in self._name_mapping.items():
            if colmap_name == _SHARED_FOCAL_LENGTH:
                self._require_close(camera_model.fx, camera_model.fy, "fx = fy")
            columns.append(camera_model.parameter(name))
        return np.stack(columns, axis=-1)

    @property
    def _name_mapping(self) -> dict[str, str]:
        """Map each COLMAP parameter name to the parameter of the camera model."""
        principal = {"cx": "cx", "cy": "cy"}
        shared = {_SHARED_FOCAL_LENGTH: "fx", **principal}
        separate = {"fx": "fx", "fy": "fy", **principal}
        match self:
            case ColmapCameraModel.SIMPLE_PINHOLE | ColmapCameraModel.SIMPLE_FISHEYE:
                return shared
            case ColmapCameraModel.PINHOLE | ColmapCameraModel.FISHEYE:
                return separate
            case ColmapCameraModel.SKEWED_PINHOLE:
                return {**separate, "s": "skew"}
            case (
                ColmapCameraModel.SIMPLE_RADIAL
                | ColmapCameraModel.SIMPLE_RADIAL_FISHEYE
            ):
                return {**shared, "k": "k1"}
            case ColmapCameraModel.RADIAL | ColmapCameraModel.RADIAL_FISHEYE:
                return {**shared, "k1": "k1", "k2": "k2"}
            case ColmapCameraModel.OPENCV:
                return {**separate, "k1": "k1", "k2": "k2", "p1": "p1", "p2": "p2"}
            case ColmapCameraModel.FULL_OPENCV:
                names = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")
                return {**separate, **{name: name for name in names}}
            case ColmapCameraModel.OPENCV_FISHEYE:
                return {**separate, **{name: name for name in ("k1", "k2", "k3", "k4")}}
            case ColmapCameraModel.FOV:
                return {**separate, "omega": "omega"}
            case (
                ColmapCameraModel.THIN_PRISM_FISHEYE
                | ColmapCameraModel.RAD_TAN_THIN_PRISM_FISHEYE
            ):
                extra = self.camera_model_type.EXTRA_PARAMETER_NAMES
                return {**separate, **{name: name for name in extra}}
            case ColmapCameraModel.SIMPLE_DIVISION:
                return {**shared, "k": "k"}
            case ColmapCameraModel.DIVISION:
                return {**separate, "k": "k"}
            case ColmapCameraModel.EUCM:
                return {**separate, "alpha": "alpha", "beta": "beta"}
            case ColmapCameraModel.EQUIRECTANGULAR:
                return {}

    def _require_close(
        self, actual: npt.ArrayLike, expected: npt.ArrayLike, condition: str
    ) -> None:
        if not np.allclose(
            actual, expected, rtol=_RELATIVE_TOLERANCE, atol=_ABSOLUTE_TOLERANCE
        ):
            raise ValueError(
                f"Cannot express the camera model as COLMAP {self.value}: requires {condition}."
            )
