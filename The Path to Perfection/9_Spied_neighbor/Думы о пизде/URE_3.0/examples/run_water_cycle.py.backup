from ure.water_cycle import WaterCycleModel, WaterState, WeatherForcing, simulate

def main():
    model = WaterCycleModel()
    initial = WaterState()
    weather = [
        WeatherForcing(precipitation_mm_day=8, temperature_c=5,
                      potential_evaporation_mm_day=2, vegetation_factor=1.0),
        WeatherForcing(precipitation_mm_day=0, temperature_c=8,
                      potential_evaporation_mm_day=3, vegetation_factor=1.0),
        WeatherForcing(precipitation_mm_day=14, temperature_c=-3,
                      potential_evaporation_mm_day=0.5, vegetation_factor=0.7),
        WeatherForcing(precipitation_mm_day=4, temperature_c=4,
                      potential_evaporation_mm_day=2, vegetation_factor=1.1),
    ]
    final_state, history = simulate(model, initial, weather)
    for item in history:
        d = item["diagnostics"]
        print(f"day {item['step'] + 1}: total={d['total_storage_after_mm']:.3f} mm, "
              f"balance residual={d['mass_balance_residual_mm']:.3e} mm")
    print("Final reservoirs:")
    for name, value in final_state.as_dict().items():
        print(f"  {name:14s}: {value:10.3f} mm")

if __name__ == "__main__":
    main()
