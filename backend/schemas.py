from typing import Annotated

from pydantic import BaseModel, Field


MovieID = Annotated[int, Field(strict=True, gt=0)]


class RecommendationRequest(BaseModel):
    liked_movie_ids: list[MovieID] = Field(default_factory=list, max_length=1000)
    watched_movie_ids: list[MovieID] = Field(default_factory=list, max_length=5000)
    top_k: int = Field(default=20, ge=1, le=20)

