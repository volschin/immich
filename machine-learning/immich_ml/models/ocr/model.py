from rapidocr.utils.typings import ModelType as RapidModelType
from rapidocr.utils.typings import OCRVersion


def resolve_rapidocr_model(model_name: str) -> tuple[OCRVersion, RapidModelType]:
    if model_name == "PP-OCRv6_medium":
        return OCRVersion["PPOCRV6"], RapidModelType["MEDIUM"]
    return (
        OCRVersion["PPOCRV5"],
        RapidModelType["MOBILE"] if "mobile" in model_name else RapidModelType["SERVER"],
    )
