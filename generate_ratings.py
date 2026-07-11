
import pandas as pd
import numpy as np
import random
from tqdm import tqdm

# Загрузка данных
df = pd.read_csv('spotify_data_clean.csv')
print(f"Загружено {len(df)} треков\n")

# Определение типов пользователей
user_types = [
    {
        'name': 'pop_mainstream',
        'like_genres': ['pop', 'dance pop', 'electropop', 'indie pop', 'synth pop', 'art pop'],
        'dislike_genres': ['metal', 'death metal', 'black metal', 'grindcore'],
        'bias': 0.3,
        'noise': 0.3,
        'count': 150
    },
    {
        'name': 'rock_metal',
        'like_genres': ['rock', 'hard rock', 'metal', 'heavy metal', 'alternative metal', 'progressive metal', 'death metal', 'black metal', 'thrash metal', 'nu metal'],
        'dislike_genres': ['pop', 'dance pop', 'electropop', 'bubblegum pop'],
        'bias': 0.2,
        'noise': 0.3,
        'count': 200
    },
    {
        'name': 'hip_hop_rap',
        'like_genres': ['hip hop', 'rap', 'trap', 'gangster rap', 'conscious hip hop', 'underground hip hop', 'boom bap', 'alternative hip hop'],
        'dislike_genres': ['country', 'folk', 'bluegrass'],
        'bias': 0.4,
        'noise': 0.3,
        'count': 120
    },
    {
        'name': 'electronic_edm',
        'like_genres': ['edm', 'house', 'techno', 'trance', 'dubstep', 'drum and bass', 'electro', 'progressive house', 'deep house', 'future bass'],
        'dislike_genres': ['rock', 'metal', 'classical', 'jazz'],
        'bias': 0.4,
        'noise': 0.4,
        'count': 130
    },
    {
        'name': 'indie_alternative',
        'like_genres': ['indie', 'alternative', 'bedroom pop', 'dream pop', 'shoegaze', 'indie rock', 'folk', 'neo-psychedelic', 'baroque pop', 'art pop'],
        'dislike_genres': ['pop', 'edm', 'hip hop', 'metal'],
        'bias': 0.2,
        'noise': 0.3,
        'count': 100
    },
    {
        'name': 'classical_ambient',
        'like_genres': ['classical', 'neoclassical', 'ambient', 'orchestral', 'medieval', 'celtic', 'soundtrack', 'minimalism'],
        'dislike_genres': ['metal', 'hard rock', 'edm', 'hip hop'],
        'bias': 0.1,
        'noise': 0.3,
        'count': 80
    },
    {
        'name': 'casual',
        'like_genres': [],
        'dislike_genres': [],
        'bias': 0.0,
        'noise': 0.8,
        'count': 200
    },
    {
        'name': 'critic',
        'like_genres': [],
        'dislike_genres': [],
        'bias': -0.5,
        'noise': 0.3,
        'count': 100
    },
    {
        'name': 'enthusiast',
        'like_genres': [],
        'dislike_genres': [],
        'bias': 0.8,
        'noise': 0.2,
        'count': 100
    }
]

# Функция расчёта оценки
def calculate_rating(song_genres, user_profile):
    if not song_genres:
        return round(random.uniform(2.5, 4.5), 1)
    
    like = 0
    if user_profile['like_genres']:
        like = len(set(song_genres).intersection(set(user_profile['like_genres'])))
    
    dislike = 0
    if user_profile['dislike_genres']:
        dislike = len(set(song_genres).intersection(set(user_profile['dislike_genres'])))
    
    base_rate = 3.0
    likes = like * 0.8
    dislikes = dislike * 0.7
    noise = random.uniform(-user_profile['noise'], user_profile['noise'])
    
    rating = base_rate + likes - dislikes + user_profile['bias'] + noise
    return round(max(1.0, min(rating, 5.0)), 1)

# ГЕНЕРАЦИЯ РЕЙТИНГОВ
print("Генерируем рейтинги...\n")

ratings_data = []
user_id_counter = 1

for user_type in user_types:
    print(f"Генерируем пользователей типа '{user_type['name']}' ({user_type['count']} шт)...")
    
    for _ in tqdm(range(user_type['count']), desc=user_type['name']):
        # Выбираем 30 случайных треков
        sampled = df.sample(150)
        
        for i, track in sampled.iterrows():
            track_genres = track['artist_genres']
            
            # Обработка жанров
            if isinstance(track_genres, float) and np.isnan(track_genres):
                track_genres = []
            elif isinstance(track_genres, str):
                track_genres = [g.strip() for g in track_genres.split(',')]
            
            rating = calculate_rating(track_genres, user_type)
            
            ratings_data.append({
                'user_id': user_id_counter,
                'track_id': track['track_id'],
                'track_name': track['track_name'],
                'artist_name': track['artist_name'],
                'rating': rating,
                'user_type': user_type['name']
            })
        
        user_id_counter += 1

ratings_df = pd.DataFrame(ratings_data)
ratings_df.to_csv('synthetic_music_ratings.csv', index=False)
print("ГЕНЕРАЦИЯ ЗАВЕРШЕНА!")

