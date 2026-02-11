# -*- coding: utf-8 -*-
"""
Kourtney Bichotte-Dunner, Mahnoor Haider, Sophia Hughes, Rebeca Benitez Reyes
DS 2500
Final Project
December 9, 2025
"""

#import libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

filepath1 = "college_skater_stats.csv"
filepath2 = "college_goaltending_stats.csv"
filepath3 = "neu_2024_skaters.csv"
filepath4 = "neu_2024_goalies.csv"
filepath5 = "pwhl_pro_players.csv"
college_skater_df = pd.read_csv(filepath1)
college_goalie_df = pd.read_csv(filepath2)
neu_skater_df = pd.read_csv(filepath3)
neu_goalie_df = pd.read_csv(filepath4)
pro_df = pd.read_csv(filepath5)

"""**Data Cleaning Process**

Here, we are cleaning the data so that we only keep skaters that played 3+ years and goalies that played 2+ years in college. For each year that a player plays in college, it correlates with a row in the data file (so if they play 4 years, they have 4 rows in the file for each year). We are only keeping the most recent record of each player, as this is more relevant to being drafted as using older seasons could misrepresent a player's present ability

After the college datasets are cleaned, we are then adding a binary [0,1] column on whether the player is drafted (1), or not (0). We will do this by doing a name comparison by player  in the college versus pro dataframes.
"""

def clean_college_data(df, player_type):
  ''' This function takes a dataframe (skaters or goalies across all colleges)
  and gives a cleaned version of the dataframe that will be used for data
  analysis. Skaters are kept if they have 3+ seasons, goalies if they have 2+.
  PARAMETERS:
  - df: the specified data frame
  - player_type: str, "skaters" or "goalies"
  RETURNS:
  - df: the cleaned dataframe
  '''

  # dropping columns with no data and dropping data from last so-many games,
  # as some players have not played in years
  try:
    if player_type == "skaters":
      columns_to_drop = ["L7D GP", "L7D G", "L7D A", "L7D PTS",
                         "L14D GP", "L14D G", "L14D A", "L14D PTS",
                         "L28D GP", "L28D G", "L28D A", "L28D PTS"]
    else:  # goalies
      columns_to_drop = ["REC", "L7D GAA", "L7D SVP", "L7D REC", "L7D SHO",
                         "L7D GAA.1", "L7D SVP.1", "L7D REC.1", "L7D SHO.1",
                         "L7D GAA.2", "L7D SVP.2", "L7D REC.2", "L7D SHO.2",
                         "Unnamed: 22", "Unnamed: 23", "Unnamed: 24"]
    df = df.drop(columns_to_drop, axis = 1)
  except:
    print("Columns already dropped")

  # splitting the player name column (this is the same for both skaters and goalies)
  try:
    player_info_split = df["Player Name"].str.split(",", expand = True)
    df['NAME'] = player_info_split[0].str.strip()
    df["CLASS"] = player_info_split[1].str.strip()
    df["POSITION"] = player_info_split[2].str.strip()
    df["UNIVERSITY"] = player_info_split[3].str.strip()
    df = df.drop(["Player Name"], axis = 1)
  except:
    print("Player Name column already split")

  # if dataset is skaters, it includes goalies. drop any goalies
  try:
    if player_type == "skaters":
      df = df[df["POSITION"] != "G"]
  except:
    print("All rows with goalies already dropped")

  # reordering the columns
  try:
    if player_type == "skaters":
      new_order = ["NAME", "CLASS", "3+?", "GP", "G", "A", "PTS", "PTPG",
                   "+/-", "PIM", "GWG", "PPG", "SHG", "GTG",
                   "ENG", "POSITION", "UNIVERSITY", "RNK", "YEAR"]
    else:  # goalies
      new_order = ["NAME", "CLASS", "GP", "MIN", "GAA", "SVP", "SHO", "SAVES",
                   "POSITION", "UNIVERSITY", "RNK", "YEAR"]
    df = df[new_order]
  except:
    print("Dataframe already re-ordered.")

  # keep only the most recent season for each player
  # skaters: 3+ seasons; goalies: 2+ seasons

  try:
    if player_type == "skaters":
      min_years = 3
    elif player_type == "goalies":
      min_years = 2

    year_counts = df.groupby("NAME")["YEAR"].nunique()
    eligible_names = year_counts[year_counts >= min_years].index
    df = df[df["NAME"].isin(eligible_names)]
    df = df.sort_values(by=["NAME", "YEAR"], ascending = [True, False])
    df = df.drop_duplicates(subset = ["NAME"], keep = "first")
  except:
    print("Dataframe already sorted, and duplicates across multiple years already dropped")

  return df

# cleaning skater dataframe
college_skater_df = clean_college_data(college_skater_df, "skaters")

# cleaning goalie dataframe
college_goalie_df = clean_college_data(college_goalie_df, "goalies")

# cleaning the PWHL Pro Dataframe

# we only care about who made it to the pro-league, so drop irrelavant columns
try:
  pro_df = pro_df.drop(["#", "Shoots", "Team", "League", "Type"], axis = 1)
except:
  print("Columns already dropped")

# we do not care if players played for multiple years; we just cared that they made the league
# dropping all duplicate players (using Name, Birthdate, Hometown as the unique identifies)
# keeping the first year that they were in the league
try:
  pro_df["Year Start"] = pro_df["Year"].str[0:4].astype(int)
  pro_df = pro_df.sort_values(by=["Name", "Year Start"], ascending=[True, True])
  pro_df = pro_df.drop_duplicates(subset=["Name", "DOB", "Home town"], keep="first")
except:
  print("Dataframe already sorted, and duplicates across multiple years already dropped")

# now dropping the remaining columns that we do not need anymore
try:
  pro_df = pro_df.drop(["DOB", "Home town", "Year"], axis = 1)
except:
  print("Columns already dropped")

# each of our datasets contain special characters. the website in which we obtained all university players
# used unconventional special characters, making name matching hard. need to fix the special characters

def clean_names(name):
  ''' This function standardizes the special characters that are used. The
  data obtained for college_skaters_df and college_goalies_df use odd special
  characters that do not align to the individual's actual name. This function
  changes the odd special character to one that matches the PWHL rosters
  PARAMETERS:
  name: str - the name of the player
  RETURNS:
  name: str - the cleaned name of the player
  '''
  # ensuring name is a string
  name = str(name)

  # defining the special character replacements
  special_character_replacements = {
        "Ã¼":"ü", "Ã¶":"ö", "Ã¤":"ä", "Ã©":"é", "Ãè":"è", "Ãê":"ê", "Ã±":"ñ",
        "Ãç":"ç", "Ã³":"ó", "�":"", "Ã":"", "ã¼":"ü", "ã¶":"ö", "ã¤":"ä",
        "ã©":"é", "ã¨":"è", "ãª":"ê", "ã¡":"á", "ã¢":"â", "ãº":"ú", "ã¹":"ù",
        "ãµ":"õ", "ã±":"ñ", "ã§":"ç", "ã³":"ó", "ã²":"ò", "":"", "": "É",
        "ã¯":"ï", '¡':'a', "¨": "è", "´": "ô", "½": "ý", "¡": "á",
        "AÈvery": 'Avery', ' ve ': 'Ève', 've-': 'Ève-'}

  for bad, good in special_character_replacements.items():
    name = name.replace(bad, good)

  # collapse extra spaces
  name = " ".join(name.split())

  # make a lowercase copy for pattern checks
  lower_name = name.lower()

  # manual fixes (use patterns instead of exact equality)

  # few names did not get cleaned when scanning, manually changing them
  if "caron" in lower_name:
    name = "Éloïse Caron"
  elif "vaniÅáová" in lower_name:
    name = 'Tereza Vanišová'
  elif 'j¸rgensen' in lower_name:
    name = 'Thea Jørgensen'
  elif 'gascon' in lower_name:
    name = "Ève Gascon"

  return name

# fixing all names in the dataframes
# apply() function source: https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.apply.html

college_skater_df["NAME"] = college_skater_df["NAME"].apply(clean_names)
college_goalie_df["NAME"] = college_goalie_df["NAME"].apply(clean_names)
pro_df["Name"] = pro_df["Name"].apply(clean_names)

def split_names(full_name):
  ''' This function will split any full name column in the college dataframes
  to a first name column and a last name column. After scanning through the data,
  it was discovered that some people have multiple last names, and some have
  multiple first names. However, everyone who has multiple first names has a
  hyphen between each of these first names, making splitting and identifying
  a first versus last name easy.
  PARAMETERS:
    full_name: string - name of the player
  RETURNS:
    pd.Series([FIRST_NAME, LAST_NAME]) - the first and last name split
  '''

  # ensuring name is a string and stripped
  full_name = str(full_name).strip()

  # first name is first index, the second index is last name based on observations
  name_breakdown = full_name.split(" ", 1)
  first_name = name_breakdown[0]
  last_name = name_breakdown[1]

  return pd.Series([first_name, last_name])

try:
  # split name columns in skaters to first and last name columns, drop name
  college_skater_df[["FIRST_NAME", "LAST_NAME"]] = college_skater_df["NAME"].apply(split_names)
  college_skater_df.drop(columns=["NAME"], inplace=True)

  # split name columns in goalies to first and last name columns, drop name
  college_goalie_df[["FIRST_NAME", "LAST_NAME"]] = college_goalie_df["NAME"].apply(split_names)
  college_goalie_df.drop(columns=["NAME"], inplace=True)

  # split name columns in pros to first and last name columns, drop name
  pro_df[["FIRST_NAME", "LAST_NAME"]] = pro_df["Name"].apply(split_names)
  pro_df.drop(columns=["Name"], inplace=True)

except:
  print('NAME columns already dropped')

# viewing college skater df
college_skater_df

# viewing college goalie df
college_goalie_df

# viewing pro df
pro_df

"""**Creating our target variable**

See which players went pro (skaters and goalies)
Compare the names from the pwhl with the names in the college_skater_stats.csv
and college_goaltending_stats.csv

Make a new column called “went pro” (predictive variable) for college students
If a college student went pro then put a 1 if not then a 0



"""

def find_name_similarity(name1, name2):
  ''' We noticed that some players have their full first name listed in one
  dataset, and a nickname listed in another. This function is designed to
  find whether two names (full name and nickname, for example), are close
  enough to be determined the same. This is to help avoid this error of saying
  someone did not go pro when in reality they did.
  PARAMETERS:
    name1: string - a name to be compared from one dataset
    name2: string - a name to be compared frome another dataset
  RETURNS:
    similar: float - a number that shows how similar one name is to another
    (1 = perfect match, 0 = not a match)
  '''

  # strip names, convert to lowercase
  name1 = str(name1).strip().lower()
  name2 = str(name2).strip().lower()

  # missing names, return 0
  if not name1 or not name2:
    return 0

  # assuming nicknames and names start with the same letter, so return 0 if not
  if name1[0] != name2[0]:
    return 0

 # compute similarity between names (counting the length of the common prefix)
  min_length = min(len(name1), len(name2))
  max_length = max(len(name1), len(name2))
  same_count = 0
  for i in range(min_length):
    if name1[i] == name2[i]:
      same_count += 1
    else:
      break
  similar = same_count / max_length

  return similar

def find_pro(college_df, pro_df, threshold = 0.25):
  ''' This function finds which players in the college dataframe ended up
  going pro. If they went pro, assigns the player a 1, and if they did not,
  it assigns the player a 0. We are assuming that players did not change their
  last names from college to professional years. So, it will be determined
  whether a player goes pro or not based on a hard match on last names as well
  as a fuzzy first-name match (nickname vs full name).
  PARAMETERS:
    college_df: dataframe - the dataframe of either college skater or goalies
    pro_df: dataframe - the dataframe containing all professional players
  RETURNS
    college_df_update: dataframe - the dataframe with an updated 0/1 column
  '''

  # copy dataframe to edit
  college_df = college_df.copy()

  # intialize went pro column, 0 as a placeholder
  college_df["WENT_PRO"] = 0

  # intialize dictionary, storing last name (key) and first name (value)
  college_dict = {}

  # loop through dataframe, add last name if not already stores
  for last, first in zip(college_df["LAST_NAME"], college_df["FIRST_NAME"]):
    last_key = str(last).strip().lower()
    first_val = str(first).strip()
    if last_key not in college_dict:
      college_dict[last_key] = []
    college_dict[last_key].append(first_val)

  # intialize pro dictionary, storing last name (key) and first name (value)
  pro_dict = {}

  # loop through dataframe, same as with college_df above
  for last, first in zip(pro_df["LAST_NAME"], pro_df["FIRST_NAME"]):
    last_key = str(last).strip().lower()
    first_val = str(first).strip()
    if last_key not in pro_dict:
      pro_dict[last_key] = []
    pro_dict[last_key].append(first_val)

  # for each index and row in college_df, extract last name and first name
  for idx, row in college_df.iterrows():
    college_last = str(row["LAST_NAME"]).strip().lower()
    college_first = str(row["FIRST_NAME"]).strip()

    # if the last name in college dictionary not in pros, they are not pro (0)
    if college_last not in pro_dict:
      continue

    # calculate name similarity (ie seeing if they have the same first name or nickname)
    pro_firstnames = pro_dict[college_last]
    best_sim = 0
    for pro_first in pro_firstnames:
      sim = find_name_similarity(college_first, pro_first)
      if sim > best_sim:
        best_sim = sim

    # if similarity score is above threshold, they are pro
    if best_sim >= threshold:
      college_df.loc[idx, "WENT_PRO"] = 1

  return college_df

# adding pro (0,1) column
college_skater_df = find_pro(college_skater_df, pro_df)
college_goalie_df = find_pro(college_goalie_df, pro_df)

def create_piechart(college_df, player_type = 'skater'):

  pro_counts = college_df["WENT_PRO"].value_counts()

  # creating labels with counts
  labels = [f'{label}\n({count})' for label, count in zip(pro_counts.index, pro_counts.values)]

  # creating pie-chart visualization
  plt.figure(figsize=(10, 7))
  plt.pie(pro_counts.values,
      labels = labels,
      autopct = '%1.1f%%',
      startangle = 90,
      colors = ['#FF6B6B', '#4ECDC4'])

  # title, setting asix, and showing
  plt.title(f'Distribution of College {player_type.title()}s:  Went Pro vs Did Not',
            fontsize = 14,
            fontweight = 'bold')
  plt.axis('equal')
  plt.show()

  # printing actual counts
  print(f"\nCollege {player_type.title()}:")
  print(pro_counts)

create_piechart(college_skater_df, player_type = 'skater')
create_piechart(college_goalie_df, player_type = 'goalie')

def clean_minutes(time_str):
  ''' The goalie minutes are the format of MM:SS:00, and there are no
  built-in functions that can easily convert this format from the string
  that it is in (in the dataframe) to a datetime format. The purpose of this
  function is to convert the string into a useable datetime format.
  PARAMETERS
    time_str: string - time in MM:SS:00 format
  RETURNS
    time converted into a float
  '''
  # ensure time is a string
  time_str = str(time_str)

  # splitting by :
  parts = time_str.split(":")

  # if less than two parts, player played 0 minutes
  if len(parts) < 2:
      return 0.0  #

  # conversting into minutes
  mins = parts[0]
  secs = parts[1]
  return int(mins) + int(secs) / 60

# viewing college skater df
college_skater_df

# viewing college goalie df
college_goalie_df

"""#** EDA: Creating New Columns Based on Data We Have**"""

# clutch performance: game-winning + game-tying
college_skater_df['Clutch_Goals'] = college_skater_df['GWG'] + college_skater_df['GTG']

# finding goal share
# first, get total team goals per university and year
team_goals = (
    college_skater_df
      .groupby(["UNIVERSITY", "YEAR"])["G"]
      .transform("sum"))

# calculating player's goal share, avoid division by zero and filling nulls
college_skater_df["GOAL_SHARE"] = (
    college_skater_df["G"] /
    team_goals.replace(0, pd.NA)
)
college_skater_df["GOAL_SHARE"] = college_skater_df["GOAL_SHARE"].fillna(0)

# Goalie: adding/deeper clean of columns of interest
# cleaning the minutes
college_goalie_df["MINUTES"] = college_goalie_df["MIN"].apply(clean_minutes)

# creating a saves per minute columns
college_goalie_df['SAVES_PER_60'] = (college_goalie_df['SAVES'] /
                                      college_goalie_df['MINUTES']) * 60

# creating a saves per game column
college_goalie_df["SAVES_PER_GAME"] = (college_goalie_df['SAVES'] /
                                       college_goalie_df['GP'])

# creating a sho per game column
college_goalie_df["SHO_PER_GAME"] = (college_goalie_df['SHO'] /
                                       college_goalie_df['GP'])

# creating column showing total number of goals they allowed in the season
college_goalie_df["GA"] = (college_goalie_df["GAA"] *
                                      (college_goalie_df["MINUTES"] / 60))

# we having saving %, but could be useful for save to shot ratio
college_goalie_df["SAVE_TO_SHOT"] = (college_goalie_df["SAVES"] /
                (college_goalie_df["SAVES"] + college_goalie_df["GA"]))

# specifying the freatures for each type of player
skater_features = ["GP","PTS","PTPG","GTG","+/-","PIM","GWG","PPG","SHG","RNK", "Clutch_Goals", "GOAL_SHARE"]
goalie_features = ["GAA","SVP","SHO","SAVES","GP","RNK", "MINUTES",
                   "SAVES_PER_60", "SAVES_PER_GAME", "SHO_PER_GAME", "GA",
                   "SAVE_TO_SHOT"]
target_label = "WENT_PRO"

# splitting our datasets into training and testing
skater_tr, skater_te = train_test_split(college_skater_df, test_size = 0.2,
                                        random_state = 0)
goalie_tr, goalie_te = train_test_split(college_goalie_df, test_size = 0.2,
                                        random_state = 0)

"""#**EDA Process**

The following functions are made so we can get an idea of the differences between players who went pro and players who did not. The goal of this exploratory data analysis is to understand which features show meaningful separation between the two groups (pro vs non-pro) and may therefore be useful predictors in our models.

## Intializing functions for EDA
"""

def get_feature_data(df, feature):
  ''' This is a helper function that extracts the feature for pros and nonpros
  PARAMETERS:
    df: dataframe - the dataframe on the type of player we are interested in
        (skater or goalie)
    feature: string or list - the name of the feature (string if one, list if
        multiple) that we are interested in seeing the difference with
  RETURNS
    pro_data: pandas.Series/pandas.DataFrame - feature data for pro players
    nonpro_data: pandas.Series/pandas.DataFrame - feature data for nonpro players
  '''
  if isinstance(feature, list):
    pro_data = df[df["WENT_PRO"] == 1][feature]
    nonpro_data = df[df["WENT_PRO"] == 0][feature]
  else:  # single string
    pro_data = df[df["WENT_PRO"] == 1][feature]
    nonpro_data = df[df["WENT_PRO"] == 0][feature]

  return pro_data, nonpro_data

def boxplot_comparison(df, feature, player_type = 'skater'):
  ''' This function creates two box plots (one for the college players who
  end up playing professionall, and another for those who did not) in order
  to compare a specified feature(s) between the two groups
  PARAMETERS
    df: dataframe - the dataframe of the type of player we are interested in
        (skater or goalie)
    feature: string - the name of the feature that we are interested in seeing
        the difference with
    player_type: string - the type of player we are looking at. The default is
        skater.
  RETURNS
    None - Renders boxplot visualizations
  '''

  # gathering pro and nonpro data
  pro_data, nonpro_data = get_feature_data(df, feature)

  # creating boxplot
  plt.boxplot([pro_data, nonpro_data], labels = ['Pros', 'Non-Pros'])

  # title and showing the plot
  plt.title(f"{feature.upper()} for Pro Versus Non-Pro {player_type.title()}s")
  plt.ylabel(feature)
  plt.show()

def scatterplot_comparison(df, features, player_type = 'skater'):
  ''' This function creates one scatterplot that plots one feature against
  another. The pro players will be plotted in green, and the non-pro players
  will be plotted in orange.
  PARAMETERS
    df: dataframe - the dataframe of the speficied player type (skater or goalie)
    features: list - the two features to be plotted against each other.
        Format of list should be [X-axis, Y-axis]
    player_type: string - the type of player we are comparing. The default is
        skater
    RETURNS:
      None. Renders a scatterplot visualization
    '''

  # specifying our x and y for the graph
  x = features[0]
  y = features[1]

  # gathering the pro and non-pro data on x and y
  pro_data_x, nonpro_data_x = get_feature_data(df, x)
  pro_data_y, nonpro_data_y = get_feature_data(df, y)

  # plotting the data
  plt.scatter(pro_data_x, pro_data_y, label = 'Pro', color = 'green',
              alpha = 0.7)
  plt.scatter(nonpro_data_x, nonpro_data_y, label = 'Non-Pro',
                color = 'orange', alpha = 0.7)

  # rendering the visualization
  plt.title(
    f"{x.upper()} vs. {y.upper()} for Pro and Non-Pro "
    f"{player_type.title()}s"
    )
  plt.xlabel(x.upper())
  plt.ylabel(y.upper())
  plt.legend()
  plt.show()

def get_correlations(df, features):
  '''This function computes the correlation matrix between a set of selected
    features and the target variable WENT_PRO. This is used during the EDA
    process to understand which features may be useful in predicting whether
    a player will go pro. Note: do not include "WENT_PRO" in features
  PARAMETERS:
    df: dataframe - the dataframe that contains our features
    features: list - list of column names to include when computing correlations
  RETURNS:
    correlation matrix (dataframe) showing pairwise correlations
    among the selected columns
  '''

  # adding "WENT_PRO" to list of features, returning the correlation matrix
  columns_to_corr = features + ["WENT_PRO"]
  return df[columns_to_corr].corr()

def draw_heatmap(matrix, title, x_label = None, y_label = None, labels = None,
                 cmap = 'coolwarm'):
  ''' This function creates a heatmap on a given matrix. If the input is a
    dataframe, the row/column labels come directly from the dataframe.
    If it is not a dataframe, the user must provide the labels.
    Sources:
    https://www.geeksforgeeks.org/python/python-isinstance-method/
    https://www.geeksforgeeks.org/python/seaborn-heatmap-a-comprehensive-guide/
  PARAMETERS:
    matrix: dataframe or 2D array - the data to visualize as a heatmap.
    title: string - the title of the heatmap visualization.
    x_label: string, optional - label for the x-axis. Default is None.
    y_label: string, optional - label for the y-axis. Default is None.
    cmap : string, optional - color scheme for the heatmap.
      Default is 'coolwarm'.
    labels: list, optional - tick labels to use when the matrix is
      not a dataframe.
    RETURNS:
      None. Renders a data visualization
    '''

  plt.figure(figsize=(12, 8))

  # if it's a dataframe, plot heatmap with two decimal places
  if isinstance(matrix, pd.DataFrame):
      sns.heatmap(data = matrix, cmap = cmap, annot = True,
              fmt = '.2f', linewidths = 0.5)

  # else, plot heatmap with whole numbers
  else:
      sns.heatmap(matrix, cmap = cmap, annot = True, fmt = "d",
                  xticklabels = labels, yticklabels = labels,
                  linewidths = 0.5)

  # adding title, labels, and showing heatmap
  plt.title(title)
  plt.xlabel(x_label)
  plt.ylabel(y_label)
  plt.tight_layout()
  plt.show()

"""## Goalie EDA"""

# Goalie EDA - Boxplot
# Observations after plotting:
# Strong predictors of going pro: SVP, GAA, SHO, RNK
# Weak or non-predictive features: SAVES, GP

for feature in goalie_features:
  boxplot_comparison(goalie_tr, feature, player_type = 'goalie')

# Goalie EDA - Scatterplot:
# scatter plots - seeing if any features display correlated behavior
scatterplot_comparison(goalie_tr, ['SHO', 'SAVES'],
                       player_type = 'goalie')
scatterplot_comparison(goalie_tr, ["SVP", "GAA"],
                       player_type = 'goalie')
scatterplot_comparison(goalie_tr, ["SVP", "SHO"],
                       player_type = 'goalie')
scatterplot_comparison(goalie_tr, ['GAA', 'SHO'],
                       player_type = 'goalie')
scatterplot_comparison(goalie_tr, ['SAVES_PER_60', 'SVP'],
                       player_type = 'goalie')

# printing the correlation matrix heatmap
goalie_corr = get_correlations(goalie_tr, goalie_features)
draw_heatmap(goalie_corr, title = "Goalie Feature Correlations (Training Set)",
    x_label = "Features", y_label = "Features")

"""## Skater EDA"""

# Goalie EDA - Boxplot
# Observations after plotting:
# strong predictors of going pro: PTPG, GWG, PPG, RNK, Clutch_goals, qulaity_goals
# weak or non-predictive features: GP, PTS, +/-, PIM, SHG
for feature in skater_features:
  boxplot_comparison(skater_tr, feature, player_type = 'skater')

# Skater EDA - Scatterplot:
# scatter plots - seeing if any features display correlated behavior
# skater_features = ["PTPG","GWG","PPG","RNK", "Clutch_Goals", "Quality_Goals"]

scatterplot_comparison(skater_tr, ['PTPG', 'RNK'], # hard to see, but significant
                       player_type = 'skater')
scatterplot_comparison(skater_tr, ['PTPG', '+/-'],
                       player_type = 'skater')
scatterplot_comparison(skater_tr, ['PTPG', 'Clutch_Goals'],
                       player_type='skater')
scatterplot_comparison(skater_tr, ['PTPG', 'PPG'], # doesn't matter
                       player_type = 'skater')
scatterplot_comparison(skater_tr, ["Clutch_Goals", "GWG"], # doesn't show anything
                       player_type = 'skater')
scatterplot_comparison(skater_tr, ["PPG", "GWG"], # doesn't show anything
                       player_type = 'skater')
scatterplot_comparison(skater_tr, ['RNK', 'GWG'],
                       player_type = 'skater')
scatterplot_comparison(skater_tr, ['RNK', 'PPG'],
                       player_type = 'skater')
scatterplot_comparison(skater_tr, ['RNK', 'Clutch_Goals'],
                       player_type = 'skater'),
scatterplot_comparison(skater_tr, ['RNK', '+/-'],
                       player_type = 'skater')

# creating heatmap for skaters
skater_corr = get_correlations(skater_tr, skater_features)
draw_heatmap(skater_corr, title = "Skater Feature Correlations (Training Set)",
    x_label = "Features", y_label = "Features")

"""## **GOALIE EDA RESULTS:**
### *Decisions on Features: What to Drop Versus Keep*

After completing the exploratory data analysis for goalies, we evaluated each feature based on visual separation between pro and non-pro players (boxplots + scatterplots), correlation with the target variable (WENT_PRO), redundancy and multicollinearity (correlation heatmap), as well as whether each statistic meaningfully reflected goalie skill (rather than team skill)

**Features that will be kept**

The following features will be kept: GAA, SVP, SHO, RNK

Each of these features demonstrated strong and meaningful separation between players who did and did not go pro


*   GAA: Pros had consistently lower goals-against averages
*   SVP: Pros maintained higher save percentages with much tighter distributions
*   SHO: Shutouts were noticeably higher for pros
*   RNK: Team ranking correlated strongly with going pro and showed a large gap between groups

**Features that will not be considered**

The following features will be dropped: SAVES, GP, SAVES_PER_60, SAVES_PER_GAME, SHO_PER_GAME, GA, SAVE_TO_SHOT

After looking at the boxplots/scatterplots/heatmap, these features are bing dropped for one or more of the following reasons: redudancy, not predictive,
not reflective of goalie skill, highly correlated with other variables, did not show a meaningful seperation in boxplot.


"""

# specifying the selected goalie features
goalie_model_features = ['SVP', 'RNK', "SHO", "GAA"]

"""## **SKATER EDA RESULTS:**
### *Decisions on Features: What to Drop Versus Keep*

These feauture demonstrated strong and mean separation between pro-players and non-pro players
*  PTPG: Pros have higher points per game with the lowest quartile higher than
*   RNK: A higher team ranking was strongly correlated with going pro
*   Clutch_Goals
*   +/-
*   GWG (highly correlated with clutch goals)
*   PPG

However there are two features that were used in the creation of the columns


*   PTPG
*   RNK
*   Clutch_Goals
*   +/-
*   PPG



The weaker correlations are

*   GP
*   GTG
*   PIM
*   SHG

The following features will be kept: PTPG, RNK, Clutch_Goals, PPG, +/-, GOAL_SHARE

"""

# specifying the selected skater features
skater_model_features = ['PTPG', 'RNK', 'Clutch_Goals', 'PPG', '+/-', "GOAL_SHARE"]

"""# **Building Predictive Model**

## Functions for Building a Predictive Model
"""

def get_features_target(training_df, testing_df, features, label):
  ''' This function extracts the X and y values from the training dataframe and
  the testing dataframe.
  PARAMETERS
    training_df: dataframe - the dataframe containing the training data
    testing_df: dataframe - the dataframe containing the testing data
    features: list - names of the feature columns used to train the model
    label: string - name of the target column being predicted
  RETURNS
    X_training: dataframe - feature values from the training dataframe.
    y_training: dataframe - label values from the training dataframe.
    X_testing: dataframe - feature values from the testing dataframe.
    y_testing: dataframe - label values from the testing dataframe.
  '''
  X_training = training_df[features]
  y_training = training_df[label]
  X_testing = testing_df[features]
  y_testing = testing_df[label]

  return X_training, y_training, X_testing, y_testing

def min_max_scaler(training_df, testing_df, features):
  ''' This function applies a min-max scaler to the given training and testing
    datasets, The Min-Max transformation rescales each feature to the range
    [0, 1], where 0 corresponds to the minimum value in the training set and 1
    corresponds to the maximum value.
  PARAMETERS:
    training_df: dataframe - the dataframe containing the training data
    testing_df: dataframe - the dataframe containing the testing data
    features: list - the features that will be scaled to [0,1]
  RETURNS:
    scaled_tr_df: dataframe - the training_df scaled
    scaled_te_df: dataframe - the testing_df
  '''
  tr_df = training_df.copy()
  te_df = testing_df.copy()

  # drop rows that have NaNs in any of the feature columns
  tr_df = tr_df.dropna(subset=features)
  te_df = te_df.dropna(subset=features)

  scaler = MinMaxScaler()
  tr_df[features] = scaler.fit_transform(tr_df[features])
  te_df[features] = scaler.transform(te_df[features])

  return tr_df, te_df, scaler

def knn_classification(training_df_scaled, testing_df_scaled, k,
                        features, label):
  ''' This function builds and applies a KNN classifer based on
  a scaled training data. It takes in specified X values to predict
  PARAMETERS
    training_df_scaled: dataframe - scaled dataframe used for training the
      model
    testing_df_scaled: dataframe - scaled dataframe used for generating
      predictions
    k: integer - number of neighbors to use
    features: list - names of the feature columns used to train the model
    label: string - name of the target column being predicted
  RETURNS
    model : KNeighborsClassifier - fitted KNN classifier trained on given data
    y_pred: array - predicted label values for the testing dataframe
    y_te: series - true label values for the testing dataframe
  '''
  # getting X and y values from training/testing dataframes
  X_tr, y_tr, X_te, y_te = get_features_target(training_df_scaled,
                                                testing_df_scaled,
                                                features, label)

  # establishing our KNN model
  model = KNeighborsClassifier(n_neighbors = k)
  model.fit(X_tr, y_tr)
  y_pred = model.predict(X_te)

  return model, y_pred, y_te

def generate_metric(y_true, y_prediction, target = None, metric = 'f1-score'):
  ''' This function computes a chosen evaluation metric for a classifier
    PARAMETERS:
      y_true: array-like or series - true label values from the testing set
      y_prediction: array-like - predicted label values from the model
      target: string, optional - class label for which the metric should be
        computed
      metric: string - evaluation metric to compute. Options include:
        accuracy, confusion, recall, precision, f1-score. Default is f1-score
    RETURNS:
      float or numpy.ndarray - value of the specificied metric
  '''

  # generating entire classification report
  report = classification_report(y_true, y_prediction, output_dict = True)

  # returning appropiate metric value based on parameter given
  if metric == 'confusion':
      return confusion_matrix(y_true, y_prediction)
  if metric == 'accuracy':
      return report['accuracy']
  if target is not None:
      return report[str(target)][metric]

def find_optimal_k(training_df_scaled, testing_df_scaled, k_values,
                   features, label, metric = "f1-score", target_class = "1"):
  ''' This function finds the best value of k to use for the KNN classification,
  based on which yields the best performance on the given metric.
  PARAMETERS:
    training_df_scaled: dataframe - scaled dataframe used for training
    testing_df_scaled: dataframe - scaled dataframe used for testing
    k_values: list - list of candidate k values to evaluate
    features: list - feature column names
    label: string - name of the target column
    metric: string - evaluation metric to use. default is 'f1-score'
      options include: accuracy, precision, recall, f1-score
  RETURNS:
    best_k: integer - the k that yielded best performance on given metric
    best_score: float - the corresponding metric value
  '''
  # tracker variables to store best k and score
  best_k = None
  best_score = None

  # for each k in list given, keep the k that has the best score
  for k in k_values:
    model, y_pred, y_true = knn_classification(training_df_scaled,
        testing_df_scaled, k, features, label)
    k_score = generate_metric(y_true, y_pred, target = target_class,
        metric = metric)
    if best_score is None or k_score > best_score:
      best_score = k_score
      best_k = k

  return best_k, best_score

def logistic_regression(training_df_scaled, testing_df_scaled, features, label):
  ''' This function establishes a logistic regression classifier using given
  training and testing data (scaled).
  PARAMETERS:
    training_df_scaled: dataframe - scaled dataframe used for training the
        model
    testing_df_scaled: dataframe - scaled dataframe used for generating
        predictions
    features: list - names of the feature columns used to train the model
    label: string - name of the target column being predicted
  RETURNS:
    model : LogisticRegression - fitted logistic regression classifier trained
      on given data
    y_pred: array - predicted label values for the testing dataframe
    y_te: series - true label values for the testing dataframe
  '''

  # getting our target
  X_tr, y_tr, X_te, y_te = get_features_target(training_df_scaled,
                                                testing_df_scaled,
                                                features, label)

  # making model, predicting y-values
  model = LogisticRegression()
  model.fit(X_tr, y_tr)
  y_pred = model.predict(X_te)

  return model, y_pred, y_te

"""# First, we are going to see how the models look if we consider ALL features (not just the ones we identified as key)"""

# scaling training and testing sets for all features
g_scaled_tr_all, g_scaled_te_all, g_scaler_all = min_max_scaler(goalie_tr,
                                                    goalie_te, goalie_features)

# creating a list of different k values, getting the best k and best score
k_values = [1, 3, 5, 7, 9]
best_k_all, best_score_all = find_optimal_k(g_scaled_tr_all, g_scaled_te_all,
              k_values, goalie_features, label = target_label, metric = "f1-score",
    target_class = "1")
print("Best k for goalies (all features):", best_k_all)
print("Best F1-score for class 1 (pro - all features):", best_score_all)

# making the knn model
g_knn_model_knn_all, g_y_pred_knn_all, g_y_true_knn_all = knn_classification(
  g_scaled_tr_all, g_scaled_te_all, best_k_all, goalie_features, target_label)

# generating the confusion matrix for the knn model
g_confusion_knn_all = generate_metric(g_y_true_knn_all, g_y_pred_knn_all,
                        metric = "confusion")
draw_heatmap(g_confusion_knn_all,
             title = "Goalie KNN Confusion Matrix (ALL Features)",
    x_label = "Predicted Label", y_label = "True Label", labels = [0, 1])

# printing all metric values from the knn for goalies
g_f1_pro_knn_all = generate_metric(g_y_true_knn_all, g_y_pred_knn_all,
                           target = "1", metric = "f1-score")
g_precision_pro_knn_all = generate_metric(g_y_true_knn_all, g_y_pred_knn_all,
                                  target = "1", metric = "precision")
g_recall_pro_knn_all = generate_metric(g_y_true_knn_all, g_y_pred_knn_all,
                               target = "1", metric = "recall")
g_accuracy_pro_knn_all = generate_metric(g_y_true_knn_all, g_y_pred_knn_all,
                               target = "1", metric = "accuracy")

print("Goalie KNN – class 1 (pro - ALL Features):")
print("\tF1-score", g_f1_pro_knn_all)
print("\tPrecision:", g_precision_pro_knn_all)
print("\tRecall:", g_recall_pro_knn_all)
print("\tAccuracy:", g_accuracy_pro_knn_all)

# making the logistic regression model with all features
g_lr_model_all, g_lr_pred_all, g_lr_true_all = logistic_regression(
    g_scaled_tr_all, g_scaled_te_all, goalie_features, target_label)

# printing all metric values from the logistic regression for goalies
g_lr_f1_all = generate_metric(g_lr_true_all, g_lr_pred_all, target="1",
                              metric = "f1-score")
g_lr_precision_all = generate_metric(g_lr_true_all, g_lr_pred_all,
                                     target = "1", metric = "precision")
g_lr_recall_all = generate_metric(g_lr_true_all, g_lr_pred_all, target="1",
                                  metric="recall")
g_lr_accuracy_all = generate_metric(g_lr_true_all, g_lr_pred_all, target="1",
                                  metric="accuracy")


print("Goalie Logistic Regression – class 1 (pro - ALL features):")
print("\tF1-score:", g_lr_f1_all)
print("\tPrecision:", g_lr_precision_all)
print("\tRecall:", g_lr_recall_all)
print("\tAccuracy:", g_lr_accuracy_all)

# generating confusion matrix
g_lr_confusion_all = generate_metric(g_lr_true_all, g_lr_pred_all,
                                     metric = "confusion")
draw_heatmap(g_lr_confusion_all,
    title = "Goalie Logistic Regression Confusion Matrix (ALL Features)",
    x_label = "Predicted Label", y_label = "True Label", labels=[0, 1])

# scaling training and testing data for skaters with all features
s_scaled_tr_all, s_scaled_te_all, s_scaler_all = min_max_scaler(skater_tr,
                              skater_te, skater_features)

# specifying different k values, and finding best k value and score
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
best_k_all, best_score_all = find_optimal_k(s_scaled_tr_all, s_scaled_te_all,
                  k_values, skater_features, label = target_label,
                  metric = "f1-score", target_class = "1")
print("Best k for skaters (ALL Features):", best_k_all)
print("Best F1-score for class 1 (pro - ALL Features):", round(best_score_all ,2))

# making the knn classification model on all skater features
s_model_knn_all, s_y_pred_knn_all, s_y_true_knn_all = knn_classification(
    s_scaled_tr_all, s_scaled_te_all, best_k_all, skater_features, target_label)

# making the confusion matrix for skater knn
s_confusion_knn_all = generate_metric(s_y_true_knn_all, s_y_pred_knn_all,
                                      metric = "confusion")

draw_heatmap(s_confusion_knn_all,
    title = "Skater KNN Confusion Matrix (ALL Features)",
    x_label = "Predicted Label", y_label = "True Label", labels = [0, 1])

# printing each of the metric values for knn with skaters
s_f1_pro_knn_all = generate_metric(s_y_true_knn_all, s_y_pred_knn_all,
                           target = "1", metric = "f1-score")
s_precision_pro_knn_all = generate_metric(s_y_true_knn_all, s_y_pred_knn_all,
                                  target = "1", metric = "precision")
s_recall_pro_knn_all = generate_metric(s_y_true_knn_all, s_y_pred_knn_all,
                               target = "1", metric = "recall")
s_accuracy_pro_knn_all = generate_metric(s_y_true_knn_all, s_y_pred_knn_all,
                               target = "1", metric = "accuracy")

print("Skater KNN – class 1 (pro - ALL Features):")
print("\tF1-score:", round(s_f1_pro_knn_all, 2))
print("\tPrecision:", round(s_precision_pro_knn_all, 2))
print("\tRecall:", round(s_recall_pro_knn_all, 2))
print("\tAccuracy:", round(s_accuracy_pro_knn_all, 2))

# making the logistic regression model on all features for skater
s_lr_model_all, s_lr_pred_all, s_lr_true_all = logistic_regression(
    s_scaled_tr_all, s_scaled_te_all, skater_features, target_label)

# printing all metric values from logistic regression for skaters
s_lr_f1_all = generate_metric(s_lr_true_all, s_lr_pred_all,
                              target="1", metric="f1-score")
s_lr_precision_all = generate_metric(s_lr_true_all, s_lr_pred_all,
                                     target="1", metric="precision")
s_lr_recall_all = generate_metric(s_lr_true_all, s_lr_pred_all,
                                  target="1", metric="recall")
s_lr_accuracy_all = generate_metric(s_lr_true_all, s_lr_pred_all,
                                  target="1", metric="accuracy")

print("Skater Logistic Regression – class 1 (pro - ALL Features):")
print("\tF1-score:", s_lr_f1_all)
print("\tPrecision:", s_lr_precision_all)
print("\tRecall:", s_lr_recall_all)
print("\tAccuracy:", s_lr_accuracy_all)

# makung the confusion matrix
s_lr_confusion_all = generate_metric(s_lr_true_all, s_lr_pred_all,
                                     metric = "confusion")
draw_heatmap(s_lr_confusion_all, title = "Skater Logistic Regression Confusion Matrix (ALL Features)",
    x_label = "Predicted Label", y_label = "True Label", labels=[0, 1])

"""# **Goalie Prediction Process**"""

# scaling the goalie training and testing data with selected features
g_scaled_tr, g_scaled_te, g_scaler = min_max_scaler(goalie_tr, goalie_te,
    goalie_model_features)

# finding best k and k score for goalie selected features
k_values = [1, 3, 5, 7, 9]
best_k, best_score = find_optimal_k(g_scaled_tr, g_scaled_te, k_values,
    goalie_model_features, label = target_label, metric = "f1-score",
    target_class = "1")
print("Best k for goalies:", best_k)
print("Best F1-score for class 1 (pro):", best_score)

# creating knn classification model on goalie selected features
g_knn_model_knn, g_y_pred_knn, g_y_true_knn = knn_classification(g_scaled_tr,
                        g_scaled_te, best_k, goalie_model_features, target_label)

# showing the confusion matrix
g_confusion_knn = generate_metric(g_y_true_knn, g_y_pred_knn, metric = "confusion")
draw_heatmap(g_confusion_knn, title = "Goalie KNN Confusion Matrix",
    x_label = "Predicted Label", y_label = "True Label", labels = [0, 1])

# printing all the metric values for the selected feature goalie knn
g_f1_pro_knn = generate_metric(g_y_true_knn, g_y_pred_knn,
                           target = "1", metric = "f1-score")
g_precision_pro_knn = generate_metric(g_y_true_knn, g_y_pred_knn,
                                  target = "1", metric = "precision")
g_recall_pro_knn = generate_metric(g_y_true_knn, g_y_pred_knn,
                               target = "1", metric = "recall")
g_accuracy_pro_knn = generate_metric(g_y_true_knn, g_y_pred_knn,
                                 target = '1', metric = 'accuracy')

print("Goalie KNN – class 1 (pro):")
print("\tF1-score:", g_f1_pro_knn)
print("\tPrecision:", g_precision_pro_knn)
print("\tRecall:", g_recall_pro_knn)
print("\tAccuracy:", g_accuracy_pro_knn)

# creating a logitic regression model on goalie selected features
g_lr_model, g_lr_pred, g_lr_true = logistic_regression(
    g_scaled_tr, g_scaled_te, goalie_model_features, target_label)

# printing all the metric values for the selected feature goalie logistic regression
g_lr_f1 = generate_metric(g_lr_true, g_lr_pred, target = "1",
                          metric = "f1-score")
g_lr_precision = generate_metric(g_lr_true, g_lr_pred, target = "1",
                                 metric = "precision")
g_lr_recall = generate_metric(g_lr_true, g_lr_pred, target = "1",
                              metric = "recall")
g_lr_accuracy = generate_metric(g_lr_true, g_lr_pred,
                                 target = '1', metric = 'accuracy')

print("Goalie Logistic Regression – class 1 (pro):")
print("\tF1-score:", g_lr_f1)
print("\tPrecision:", g_lr_precision)
print("\tRecall:", g_lr_recall)
print("\tAccuracy:", g_lr_accuracy)

# showing confusion matrix for selected feature goalies logistic regression
g_lr_confusion = generate_metric(g_lr_true, g_lr_pred, metric="confusion")
draw_heatmap(g_lr_confusion, title = "Goalie Logistic Regression Confusion Matrix",
    x_label = "Predicted Label", y_label = "True Label", labels=[0, 1])

"""# Skater Prediciton P"""

# scaling training and testing data for selected features on skaters
s_scaled_tr, s_scaled_te, s_scaler = min_max_scaler(skater_tr, skater_te,
    skater_model_features)

# finding the best k value for knn modeling
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
best_k, best_score = find_optimal_k(s_scaled_tr, s_scaled_te, k_values,
    skater_model_features, label = target_label, metric = "f1-score",
    target_class = "1")
print("Best k for skaters:", best_k)
print("Best F1-score for class 1 (pro):", round(best_score,2))

# creating the knn classification for skaters selected features
s_knn_model_knn, s_y_pred_knn, s_y_true_knn = knn_classification(s_scaled_tr,
                        s_scaled_te, best_k, skater_model_features, target_label)

# making the heatmap
s_confusion_knn = generate_metric(s_y_true_knn, s_y_pred_knn, metric = "confusion")

draw_heatmap(s_confusion_knn, title = "Skater KNN Confusion Matrix",
    x_label = "Predicted Label", y_label = "True Label", labels = [0, 1])

# printing the metrics for knn skater selected features
s_f1_pro_knn = generate_metric(s_y_true_knn, s_y_pred_knn,
                           target = "1", metric = "f1-score")
s_precision_pro_knn = generate_metric(s_y_true_knn, s_y_pred_knn,
                                  target = "1", metric = "precision")
s_recall_pro_knn = generate_metric(s_y_true_knn, s_y_pred_knn,
                               target = "1", metric = "recall")
s_accuracy_pro_knn = generate_metric(s_y_true_knn, s_y_pred_knn,
                                 target = '1', metric = 'accuracy')

print("Skater KNN – class 1 (pro):")
print("\tF1-score:", round(s_f1_pro_knn, 2))
print("\tPrecision:", round(s_precision_pro_knn, 2))
print("\tRecall:", round(s_recall_pro_knn, 2))
print("\tAccuracy:", s_accuracy_pro_knn)

# making a logistic regression on selected features for skaters
s_lr_model, s_lr_pred, s_lr_true = logistic_regression(
    s_scaled_tr, s_scaled_te, skater_model_features, target_label)

# printing metric values for logistic regression selected features
s_lr_f1 = generate_metric(s_lr_true, s_lr_pred, target="1", metric="f1-score")
s_lr_precision = generate_metric(s_lr_true, s_lr_pred, target="1", metric="precision")
s_lr_recall = generate_metric(s_lr_true, s_lr_pred, target="1", metric="recall")
s_lr_accuracy = generate_metric(s_lr_true, s_lr_pred,
                                 target = '1', metric = 'accuracy')

print("Skater Logistic Regression – class 1 (pro):")
print("\tF1-score:", s_lr_f1)
print("\tPrecision:", s_lr_precision)
print("\tRecall:", s_lr_recall)
print("\tAccuracy:", s_lr_accuracy)

# generating confusion matrix
s_lr_confusion = generate_metric(s_lr_true, s_lr_pred, metric="confusion")
draw_heatmap(s_lr_confusion, title = "Skater Logistic Regression Confusion Matrix",
    x_label = "Predicted Label", y_label = "True Label", labels=[0, 1])

"""# **Analysis of the Models**

## *Deciding Which Model to Use for Each Player Type*

## Goalies (selected features):
The KNN Classification and Logistic Regression both yielded a result with TP = 1 and FN = 1. However, in the KNN Classification, there was a single false positives where as the Logistic Regression had no false positives. With the Logistic Regession, all of the evaluation metrics (f1-score, precision, and recall) were higher than those for the KNN Classification. Therefore, we determined that the Logistic Regression is a better model for predicting which college goalies will be drafted.

## Skaters (selected features):
While Logistic Regression achieved perfect precision (1.0), it did so by predicting very few players as pros. The recall score was 0.2, which indicates that it missed many of the true pros (high false negatives). The KNN Classification, on the other hand, has both a higher recall than the Logistic Regression. Although the KNN  Classification does introduce a few false positives, it captures more actual pros. This is important as the dataset is imbalances where only a small propotion of skaters do end up going pro.

## So:
* Goalies → Logistic Regression
* Skaters → KNN Classification

## Justification on Using Selected Features Versus All Features:

For Goalies, the Logistic Regression had identical performances when using all features versus those selected during our EDA stage. We decided to use the selected features rather than all features as dropping the extra features does not harm (or add anything) to performance.

As for Skaters, the KNN Classification with the selected features yieled in a F1-score of 0.52, and the KNN Classification with all features resulted with a F1-score of 0.59. Although using all features slightly improved F1-score (as well as the recall score) for skaters, the increase was small. We chose to pursue the KNN Classification model with the selected features as a means to reduce dependency on noisy or redundant variables, avoid multicollinearity, and improve interpretability. This aligns with our EDA findings and results in a more stable, generalizable model. The KNN Classification with selected features did, however, result in a higher precision score. This means that there are fewer false positives, causing the predictions to be more reliable and trustworthy for coaches and/or teams. Additionally, KNN Classifications meaures the distance between players, so having more features (as in with our classification with all features) causes the distance between points becomes less meaningful. Additionally, unlike Logistic Regression, the KNN Classification model cannot learn to ignore bad features. So when we include a weak predictor, the KNN treats it as equally important as strong predictors and increases the misclassification.


# Predicting Which Northeastern Players Will Go Pro:

PLEASE NOTE: as you are running this on a reduced dataset, the results are different. Please refer to our project report for the anaylsis of everything on the full dataset - the intructors told us that the report should be on the full dataset, and that it is okay that our predictions differ slightly as you are running the reduced dataset

"""

def clean_northeastern_dataframe(df):
  ''' This function cleans a given Northeastern player dataframe
  PARAMETERS:
    df: dataframe
      a dataframe of Northeastern players
  RETURNS
    df: dataframe
      a cleaned version of the given dataframe
  '''
  # drop rows with completely missing data if necessary
  df = df.dropna(how='all')

  # replace missing RNK values with 8 (the team's ranking)
  df["RNK"] = df["RNK"].fillna(8)

  return df

# clean the dataframes for neu skaters and goalies
neu_goalie_df = clean_northeastern_dataframe(neu_goalie_df)
neu_skater_df = clean_northeastern_dataframe(neu_skater_df)

# viewing neu_goalie_df
neu_goalie_df

# viewing neu_skater_df
neu_skater_df

def prepare_neu_dataframe(df, feature_list, player_type = 'skater'):
  """
  This function cleans the Northeastern player dataframes and extracts columns
  used in the model development, based on a given player type (goalie or skater)
  PARAMETERS:
    df: dataframe - the dataframe of players
    feature_list: list - the features used to train the model
    player_type: string - the player type corresponding to the dataframe.
      The default is 'skater'
  RETURNS:
    The cleaned and updated Northeastern player datafame along with the names
    that correspond to each row
  """
  # copying dataframe
  df = df.copy()

  # cleaning if player given is skater
  if player_type == "skater":

    # converting relevant columns
    numeric_columns = ["RNK","GP","G","PTS","PPG","+/-","GWG","GTG"]
    for column in numeric_columns:
      df[column] = pd.to_numeric(df[column], errors='coerce')

    # compute derived features used for training the model
    df['Point_Rate'] = df["PTS"] / df['GP']
    df["PTPG"] = df["PTS"] / df["GP"]
    df["Clutch_Goals"] = df["GWG"] + df["GTG"]
    total_goals = df["G"].sum()
    df["GOAL_SHARE"] = df["G"] / total_goals

    X_neu_skaters = df[feature_list].copy()
    X_neu_skaters = X_neu_skaters.apply(pd.to_numeric, errors = "coerce")
    skater_names = df['Player']
    return X_neu_skaters, skater_names

  # if goalie was given
  else:

    # rename the columns to match that in our model
    df.rename(columns={"SV%": "SVP", "AVG": "GAA"}, inplace=True)
    numeric_columns = ["SVP","RNK","SHO","GAA"]
    for column in numeric_columns:
      df[column] = pd.to_numeric(df[column], errors = 'coerce')

    X_neu_goalies = df[feature_list].copy()
    X_neu_goalies = X_neu_goalies.apply(pd.to_numeric, errors = "coerce")
    goalie_names = df['Player']

    return X_neu_goalies, goalie_names

def scale_northeastern_players(df, scaler, features, player_type = 'skaters'):
  ''' This function applies Min-Max-Scaling to a given Northeastern dataframe,
  using the same scaling as used on our training and testing features.
  PARAMETERS:
    df: dataframe
      a given northeastern dataframe
    scaler: sklearn.preprocessing.MinMaxScaler (fitted)
      the trained Min-Max scaler used on the model's training data
    features: list
      list of feature names (columns) to extract and scale
    player_type: string
      the type of player we are scaling features for (goalie or skater)
      the default is skater
  RETURNS:
    X_neu_scaled: array
      scaled feature matrix ready to be passed into the predictive model
    names: list of strings
      list of player names corresponding to each row in `X_neu_scaled`
    '''

  # applying the scaler on prepared dataframe
  X_neu, names = prepare_neu_dataframe(df, features, player_type)
  X_neu_scaled = scaler.transform(X_neu)
  return X_neu_scaled, names

def logistic_probability(X_scaled, model, names):
  ''' This function generates predicted outcomes and probabilities for Northeastern players
  using a trained Logistic Regression model.
  source: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
  PARAMETERS:
    X-scaled: array
      scaled feature matrix for Northeastern players
    model: sklearn.linear_model.LogisticRegression
      fitted Logistic Regression model used to generate predictions and
      class probabilities
    names: series or list
      player names corresponding to each row in X_scaled
  RETURNS:
    result_df : dataframe
        a dataframe containing name, predictied probabilty of going pro,
        and whether they are predicted to go pro
  '''

  # generating predictions, extracting probailities, and storing in dataframe
  y_prediction = model.predict(X_scaled)
  probability = model.predict_proba(X_scaled)[:,1]
  result_df = pd.DataFrame({"Player": names.values,
                            "Predicted_Pro": y_prediction,
                            "Pro_Probability": probability})
  return result_df

# scaling northeastern goalies data
neu_goalies_scaled, neu_goalies_names = scale_northeastern_players(
    neu_goalie_df, g_scaler, goalie_model_features, player_type = "goalie")

# generating the logistic probablity results
neu_goalies_predictions = logistic_probability(neu_goalies_scaled, g_lr_model,
                                              neu_goalies_names)

# showing dataframe
print(neu_goalies_predictions)

"""KNN Classifier Predictor"""

# scaling northeastern skaters data
neu_skaters_scaled, neu_skaters_names = scale_northeastern_players(
    neu_skater_df, s_scaler, skater_model_features, player_type = "skater")

# make predictions using the trained KNN model
neu_skaters_pred_knn = s_knn_model_knn.predict(neu_skaters_scaled)

# gets the probability of going pro
neu_skaters_prob_knn = s_knn_model_knn.predict_proba(neu_skaters_scaled)[:,1]

# create results dataframe
neu_skaters_predictions_knn = pd.DataFrame({
    "Player": neu_skaters_names.values,
    "Predicted_Pro": neu_skaters_pred_knn,
    "Pro_Probability": neu_skaters_prob_knn
})

# showing dataframe
neu_skaters_predictions_knn

# creating a summary table
print("-"*60)
print("FINAL PREDICTIONS - NORTHEASTERN GOALIES (Logistic Regression)")
print("-"*60)
print(neu_goalies_predictions)
print("\n" + "-"*60)
print("FINAL PREDICTIONS - NORTHEASTERN SKATERS (KNN)")
print("-"*60)
print(neu_skaters_predictions_knn)

# print summary of predictions
print("\n" + "-"*60)
print("SUMMARY")
print("-"*60)
print(f"Goalies predicted to go pro: {neu_goalies_predictions['Predicted_Pro'].sum()}")
print(f"Skaters predicted to go pro: {neu_skaters_predictions_knn['Predicted_Pro'].sum()}")

"""# Anaylsis of Predictions

## Skaters
Defining new boxplot, scatterplot, and bar chart functions. We are not resuing the boxplot and scatterplot functions defined earlier as they were established and designed for EDA purposes. The functions that will be defined now are designed for predicted versus non-predicted player anaylsis.


"""

# rebuilding and ceating a full dataframe with skater features and prediction output
X_neu_skaters, skater_names = prepare_neu_dataframe(
    neu_skater_df,
    skater_model_features,
    player_type="skater"
)

neu_skaters_full_df = X_neu_skaters.copy()
neu_skaters_full_df["Player"] = skater_names.values
neu_skaters_full_df["Predicted_Pro"] = neu_skaters_pred_knn
neu_skaters_full_df["Pro_Probability"] = neu_skaters_prob_knn
neu_skaters_full_df["GOAL_SHARE"] = neu_skaters_full_df["GOAL_SHARE"] * 100

# use the predictions already computed to make full goalie dataframe
X_neu_goalies, goalie_names = prepare_neu_dataframe(
    neu_goalie_df,
    goalie_model_features,
    player_type="goalie"
)

neu_goalies_full_df = X_neu_goalies.copy()
neu_goalies_full_df["Player"] = goalie_names.values
neu_goalies_full_df["Predicted_Pro"] = neu_goalies_predictions["Predicted_Pro"].values
neu_goalies_full_df["Pro_Probability"] = neu_goalies_predictions["Pro_Probability"].values

# viewing full goalie dataframe
# neu_goalies_full_df

# viewing full skater dataframe
# neu_skaters_full_df

def get_predictions(df):
  ''' This is a helper function that extracts the predictions of players.
  PARAMETERS:
    df: dataframe
      a dataframe of northeatern players
  RETURNS:
    not_pred: dataframe
      dataframe of those not predicted to go pro
    pred: dataframe
      dataframe of those predicted to go pro
  '''

  # extracting those not predicted and those predicted to go pro
  not_pred = df[df["Predicted_Pro"] == 0]
  pred = df[df["Predicted_Pro"] == 1]
  return not_pred, pred

def get_features(df, feature):
  '''Extracts the values of a specified feature for two groups of players:
  those predicted to go pro and those not predicted to go pro.
  PARAMETERS:
    df : dataframe
      dataframe containing prediction results and player features.
    feature : string
      name of the feature to extract.
  RETURNS:
    not_pred_values : series
      feature values for players not predicted to go pro
    pred_values : series
      feature values for players predicted to go pro
  '''

  # split the dataframe based on prediction
  not_pred, pred = get_predictions(df)

  # extract the requested feature values
  not_pred_values = not_pred[feature].dropna()
  pred_values = pred[feature].dropna()
  return not_pred_values, pred_values

def boxplot_predictions(df, feature):
  ''' This function creates a boxplot visualzation comparing those predicted
  and not predicted to go pro based on a given feature
  PARAMETERS:
    df: dataframe
      dataframe of Northeastern players and whether they're predicted to go
      pro or not
    feature: string
      feature to compare predicted and non-predicted pros
    RETURNS:
      none - renders a data visualization
  '''
  # getting predicted values on feature
  not_pred_values, pred_values = get_features(df, feature)

  # plotting not predicted vs predicted
  plt.boxplot([not_pred_values, pred_values],
              labels = ['Not Predicted Pro', 'Predicted Pro'])

  # titling and labeling
  plt.title(f"{feature.upper()} for Predicted v.s. Not Predicted Pro Players")
  plt.ylabel(feature)
  plt.show()

def scatterplot_predictions(df, features):
  ''' This function creates a scatterplot plotting two features against each
  other, and highlighting the players predicted to go pro versus not
  PARAMETERS:
    df: dataframe
      Northeastern dataframe specifying whether player is predicted to go
      pro or not
    features: list
      list where first feature is x-axis, second is y-axis
  RETURNS:
    none - renders data visualization
  '''

  # specifying x and y from list
  X, y = features

  # getting predictions
  not_pred, pred = get_predictions(df)

  # scatter for not predicted pro
  plt.scatter(not_pred[X], not_pred[y], color = 'orange',
      alpha = 0.7, label = 'Not Predicted Pro')

  # scatter for predicted pro
  plt.scatter(pred[X], pred[y], color = 'green',
      alpha = 0.7, label = 'Predicted Pro')

  # labeling and showing
  plt.title(f"{X.upper()} v.s. {y.upper()} for Predicted and Non-Predicted Players")
  plt.xlabel(X.upper())
  plt.ylabel(y.upper())
  plt.show()

def barchart_predictions(df, features):
  """ Creates a grouped bar chart comparing average feature values
  between predicted-pro and not-predicted-pro players.
  PARAMETERS:
    df: dataframe
      Northeastern dataframe specifying whether player is predicted to go
      pro or not
    features: list
      list where first feature is x-axis, second is y-axis
  RETURNS:
    none - renders data visualization
  """
  # split into predicted vs not predicted
  not_pred, pred = get_predictions(df)

  # Means for each feature
  mean_not_pred = [not_pred[feature].mean() for feature in features]
  mean_pred = [pred[feature].mean()     for feature in features]

  # x-axis positions
  x = list(range(len(features)))
  width = 0.35  # width of each bar

  plt.figure(figsize=(12, 6))

  # plotting not predicted
  plt.bar(
      [i - width/2 for i in x],
      mean_not_pred,
      width = width,
      label = "Not Predicted Pro",
      color = "orange")

  # plotting predicted pro
  plt.bar(
      [i + width/2 for i in x],
      mean_pred,
      width=width,
      label="Predicted Pro",
      color="green")

  plt.xticks(x, [feature.upper() for feature in features], rotation = 45,
             ha = 'right')
  plt.ylabel("Average Value")
  plt.title("Feature Averages: Predicted vs Not-Predicted Pro Players")
  plt.legend()
  plt.tight_layout()
  plt.show()

def plot_pro_probability_barchart(df, title = "Predicted PWHL Probability for Northeastern Players"):
  """
  Creates a horizontal bar chart showing each player's predicted probability
  of going pro, sorted from lowest to highest. Predicted pros are colored green,
  non-pros are colored orange.
  Source: https://matplotlib.org/stable/gallery/lines_bars_and_markers/barh.html

  PARAMETERS
    df : dataframe
      northeastern player dataframe
      must contain columns ["Player", "Pro_Probability", "Predicted_Pro"]
    title : string
        title for the plot
        default is Predicted PWHL Probability for Northeastern Players
  RETURNS
    none - renders a horizontal barchart visualization
  """
  # sorting from lowest to highest probability
  df_sorted = df.sort_values(by="Pro_Probability", ascending=True)

  # making players and probabilities into list, making y position
  players = df_sorted["Player"].tolist()
  y_pos = np.arange(len(players))
  probabilities = df_sorted["Pro_Probability"].tolist()

  # green for predicted pro, orange otherwise
  colors = ["green" if prediction == 1 else "orange" for prediction in df_sorted["Predicted_Pro"]]

  # plotting
  fig, ax = plt.subplots(figsize=(10, 8))
  ax.barh(y_pos, probabilities, align = 'center', color = colors)
  ax.set_yticks(y_pos, labels=players)

  # highest probability at the top
  ax.invert_yaxis()

  # labeling and titling
  ax.set_xlabel("Predicted Probability of Going Pro")
  ax.set_title(title)

  # adding probability text labels
  for i, v in enumerate(probabilities):
      ax.text(v + 0.01, i, f"{v:.2f}", va = 'center')

  # showing plot, x will range from 0 to 1
  plt.xlim(0, 1)
  plt.tight_layout()
  plt.show()

def plot_feature_grouped_bars(college_df, neu_df, features, title):
  """
  Creates grouped bar charts comparing pro goalie average, non-pro goalie
  average, and each Northeastern goalie as individual bars for each specified
  feature.
  PARAMETERS:
    college_df: dataframe
      dataframe of all college players
    neu_df: dtaframe of northeasten players
    feature: list
      list of features to contain different bars for
    title: string
      title of the plot
    RETURNS:
      none - renders a data visualization
  """
  # split pro and non-pro
  pro_df = college_df[college_df["WENT_PRO"] == 1]
  non_df = college_df[college_df["WENT_PRO"] == 0]

  # averages for pros and non-pros
  pro_avgs = [pro_df[feature].mean() for feature in features]
  non_avgs = [non_df[feature].mean() for feature in features]

  # putting goalies into a list
  neu_by_goalie = []
  for i in range(len(neu_df)):
    goalie_stats = []
    for feature in features:
      goalie_stats.append(neu_df.iloc[i][feature])
    neu_by_goalie.append(goalie_stats)

  # specifying labels and colors
  neu_goalie_names = neu_df["Player"].tolist()
  labels = ["Pro Avg", "Non-Pro Avg"] + neu_goalie_names
  colors = ["green", "orange", "blue", "purple", "red"]

  # combining into groups
  groups = [pro_avgs, non_avgs] + neu_by_goalie

  # plotting
  bar_width = 0.12
  x = np.arange(len(features))

  plt.figure(figsize=(14, 6))

  # creating bars for each group
  for i, group_vals in enumerate(groups):
    bar_positions = x + i * bar_width
    plt.bar(bar_positions, group_vals, width = bar_width,
    label = labels[i], color = colors[i], edgecolor = 'grey')

  # creating x-ticks
  middle = x + (len(groups) * bar_width) / 2
  plt.xticks(middle, [feature.upper() for feature in features],
      rotation = 45, ha = 'right')

  # using log scale to fit in one graph, labeling and showing
  plt.yscale("log")
  plt.title(title)
  plt.ylabel("Value")
  plt.xlabel("Features")
  plt.legend()
  plt.tight_layout()
  plt.show()

# combining skaters and goalies into one dataframe, making barchart showing
# probability of going pro
neu_players_combined = pd.concat([neu_skaters_full_df, neu_goalies_full_df], ignore_index=True)
plot_pro_probability_barchart(neu_players_combined)

# creating box plot on ptpg and goal share for skaters
boxplot_predictions(neu_skaters_full_df, "PTPG")
boxplot_predictions(neu_skaters_full_df, "GOAL_SHARE")

# creating scatter plots on skatters
scatterplot_predictions(neu_skaters_full_df, ["PTPG", "GOAL_SHARE"])
scatterplot_predictions(neu_skaters_full_df, ["Clutch_Goals", "PTPG"])

# plotting all selected features for skaters (except for rank)
plot_features = skater_model_features.remove("RNK")
barchart_predictions(neu_skaters_full_df, skater_model_features)

"""## Goalies"""

# plotting the differences between goalies predicted and not predicted to go pro and all northeastern goalies
plot_feature_grouped_bars(college_goalie_df, neu_goalies_full_df,
                          goalie_model_features,
                          title = "Goalie Comparison: Pro v.s. Non-Pro v.s NEU")




