"""Справочник рецептов бетона (пропорции по массе)."""

RECIPES = {
    "M100": {"cement": 1, "sand": 4, "gravel": 6, "water_ratio": 0.6, "cement_per_m3": 200},
    "M200": {"cement": 1, "sand": 3, "gravel": 4, "water_ratio": 0.55, "cement_per_m3": 280},
    "M300": {"cement": 1, "sand": 2, "gravel": 4, "water_ratio": 0.5, "cement_per_m3": 350},
    "M400": {"cement": 1, "sand": 1.5, "gravel": 3, "water_ratio": 0.45, "cement_per_m3": 420},
}
