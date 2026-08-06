import pandas as pd
import fastf1 as f

class GenerateRaceData:

    def __get_calendar(cls, races):
        races = {}
        years = races

        for year in range(0, len(years)):
            get_schedule = f.get_event_schedule(years[year])

            races[years[year]] = get_schedule['Country']
        
        return races
    
    def __get_race(cls, year, track):
        try:
            race = f.get_session(year, track, 'R')
            race.load()
            
            # ADD THIS CHECK:
            if race.laps is None or len(race.laps) == 0:
                print(f"Skipping {year} {track}: Lap data is empty/unavailable.")
                return []
            
        except Exception as e:
            print(f"Error loading {track}: {e}")
            return []
        
        return race
    
    def __populate_csv(cls, year, track):

        rows = []

        race = cls.__get_race(year, track)

        total_laps = race.total_laps # Returns total laps of the race

        laps = race.laps # Data for all the laps
        total_temp_rows = len(race.weather_data['AirTemp']) # Rows of weather data
        # Increment value for weather data
        temp_rows = float(total_temp_rows) / float(total_laps)
        # Dictionary to store gaps per lap
        leader_gaps = {}

        weather_count = temp_rows
        race_winner = race.results.iloc[0]['DriverNumber']

        for lap_number in range(1, total_laps + 1):

            #Get all driver data for the current lap
            lap_driver_data = race.laps[laps['LapNumber'] == lap_number]

            #Get the person in first place for the current lap
            first_place = lap_driver_data[lap_driver_data['Position'] == 1]
            second_place = lap_driver_data[lap_driver_data['Position'] == 2]

            if first_place.empty:
                continue

            driver_id = first_place['Driver'].values[0]

        
            laps_remaining = total_laps - lap_number # Get remaining laps
            # Get gap to second place for current lap
            gap_to_p2 = (second_place.Time.values[0] - first_place.Time.values[0]) / pd.Timedelta(seconds=1)
            leader_gaps[lap_number] = gap_to_p2

            # Logic to work out gap trend over three laps
            if lap_number > 3:
                gap_trend_3 = (gap_to_p2 - leader_gaps[lap_number - 3]) / 3
            else:
                gap_trend_3 = 0
            
            pitted_this_lap = 1 if pd.notna(first_place['PitInTime'].values[0]) else 0

            stint = first_place['Stint'].values[0]

            pit_duration = 0
            if pitted_this_lap:

                next_lap = laps[(laps['Driver'] == driver_id) & (laps['LapNumber'] == lap_number + 1)]
                if next_lap.empty == False:
                    in_time = first_place['PitInTime'].values[0]
                    out_time = next_lap['PitOutTime'].values[0]
                    # Calculate duration in seconds
                    pit_duration = (out_time - in_time) / pd.Timedelta(seconds=1)

            lap_time = first_place['LapTime'].values[0]
            personal_best = 1 if first_place['IsPersonalBest'].values[0] else 0

            fresh_tire = 1 if first_place['FreshTyre'].values[0] else 0
            tire_compound = first_place.Compound.values[0] # Current lap tire compound
            tire_age = first_place.TyreLife.values[0] # Current lap tire age
            # Force string conversion before the check
            raw_status = first_place['TrackStatus'].values[0]
            status_str = str(raw_status).split('.')[0] # Remove .0 if it became a float

            safety_car = 1 if any(code in status_str for code in ['4', '6', '7']) else 0

            if weather_count >= total_temp_rows - 1:
                weather_count = total_temp_rows - 1

            # Current lap air temp
            air_temp = race.weather_data.iloc[round(weather_count), 1]
            # Current lap track temp
            track_temp = race.weather_data.iloc[round(weather_count), 5]
            # Current lap rain check (is it raining this lap)
            rain_raw = race.weather_data.iloc[round(weather_count), 4]
            rain = 1 if rain_raw else 0
            weather_count += temp_rows

            label = 1 if first_place['DriverNumber'].values[0] == race_winner else 0

            rows.append({
                'track': track,
                'lap': lap_number,
                'lap_time': lap_time,
                'personal_best': personal_best,
                'stint': stint,
                'pitted_this_lap': pitted_this_lap,
                'pit_duration': pit_duration,
                'laps_remaining': laps_remaining,
                'gap_to_p2': gap_to_p2,
                'gap_trend_3': gap_trend_3,
                'tire_compound': tire_compound,
                'fresh_tire': fresh_tire,
                'tire_age': tire_age,
                'safety_car': safety_car,
                'air_temp': air_temp,
                'track_temp': track_temp,
                'rain': rain,
                'label': label
            })

        return rows
    
    @classmethod
    def generate(cls, races:list):

        """
        
        Generates a .csv file that contains race data from the races specified in the 'races' parameter
        
        """

        table = []
        races: dict = cls.__get_calendar(races)

        for year, tracks in races.items():
            for track in tracks:
                print(f'[FETCHING DATA FOR {year} and {track}]')
                table.extend(cls.__populate_csv(year, track))

        df = pd.DataFrame(table)
        df.to_csv('f1_data.csv', index=True)
        