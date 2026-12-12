from pathlib import Path
import pandas as pd
import numpy as np
import os
from DeckDataParser import DeckDataParser

class DataParser:
    def __init__(self, IDs = False, Trophies = False, Features = False, Data = "RawData", OneHot = False):
        # Folder with all Data
        self.folder_path = Path(Data)

        # A list of all file names in the folder Data
        self.file_names = [f.name for f in self.folder_path.iterdir() if f.is_file()]

        # n is the number of matches in RawData
        print("Counting total rows across all files...")
        self.n = 0
        os.chdir(self.folder_path)
        for file_name in self.file_names:
            with open(Path(file_name), 'r') as f:
                file_rows = sum(1 for _ in f) 
                self.n += file_rows
        print(f"Total rows detected: {self.n:,}")
        os.chdir('..')

        # List of game mode IDs that we want to actually use 
        self.ids = [72000006, 72000009]
        self.use_IDs = IDs

        self.trophies = Trophies
        self.features = Features

        self.deckDataParser = DeckDataParser("cards_i18n.json", "card_data.json")

        # m is the number of features, right now it is unique card count plus 2
        self.m = 0
        if self.trophies:
            self.m = self.m + 2
        if self.features:
            self.m = self.m + 16

        self.OneHot = OneHot
        if OneHot:
            self.m = 16
    '''
        Takes in a vector of 8 card IDs
        Returns a vector the size of all unique cards. Each cell is 1 if that card is in deck, 0 otherwise
    '''
    def get_card_vector(self, card_list):
        vector = np.zeros(len(self.card_to_index))
        for cid in card_list:
            if cid in self.card_to_index:
                vector[self.card_to_index[cid]] = 1.0
        return vector

    '''
        Returns the data from the file corresponding to the file number argument, where n is matches in this file
        Returns an input matrix of size n X m with n matches. We have K as the number of cards 
        Each row is of the form:
        [p1 trophies, p2 trophies, Indicator for card 1, ..., Indicator for card K]
        Returns an output matrix of size n X 1 with results of n matches. Each row is of the form:
        [p1 crown count- p2 crown count]
    '''
    def return_data_per_file(self, file_number, Raw_Score =False):
        print(f"Parsing File {file_number}:")
        file_name = self.file_names[file_number]
        data_frame = pd.read_csv(file_name)

        # Make the csv file a matrix and delete user tags and date of match
        input_matrix = np.delete(data_frame.to_numpy(), [0,2, 13], axis=1)

        # Delete any matches with IDs not specificied in self.ids
        if self.use_IDs:
            mask = np.isin(input_matrix[:, 0], self.ids)  
            input_matrix = input_matrix[mask, :]

        # Delete match ID since we know it has to be one of specified IDs
        input_matrix = np.delete(input_matrix, 0, axis=1)

        p1_decks, p1_valid = self.deckDataParser.parse_batch(input_matrix[:, 2:10])
        p2_decks, p2_valid = self.deckDataParser.parse_batch(input_matrix[:, 12:20])
        
        both_valid = p1_valid & p2_valid
        
        # Filter everything to the rows where both decks were valid
        player_one_deck_matrix = p1_decks[both_valid[p1_valid]]
        player_two_deck_matrix = p2_decks[both_valid[p2_valid]]


        # Take the crown count out of the matrix
        # Put them into a output vector where each row is [count of player 1,  count of player 2]
        output_matrix = np.column_stack([input_matrix[:, 1], input_matrix[:, 11]])[both_valid]

        # Deck matrix is the features of both player's decks
        deck_matrix = np.column_stack([player_one_deck_matrix,  player_two_deck_matrix])

        # Add all features to this list before stacking them by column
        matrix_without_score = np.delete(input_matrix, [1, 11], axis=1)[both_valid]

        # Create the final input matrix
        if self.trophies:
            input_matrix = np.column_stack([matrix_without_score[:, 0], matrix_without_score[:, 9]])
            print(input_matrix.shape)
        if self.features:
            input_matrix = np.column_stack([deck_matrix, matrix_without_score[:, 0], matrix_without_score[:, 9]])
            print(input_matrix.shape)

        clean_X_matrix = input_matrix.astype(np.float32)
        clean_Y_matrix = output_matrix.astype(np.float32)

        print(f"Parsed Input: {clean_X_matrix.shape}, Parsed Output: {clean_Y_matrix.shape}")
        return (clean_X_matrix, clean_Y_matrix)
    
    def return_data_per_file_for_IDs(self, file_number):
        print(f"Parsing File {file_number}:")
        file_name = self.file_names[file_number]
        data_frame = pd.read_csv(file_name)
        
        # Make the csv file a matrix and delete user tags and date of match
        input_matrix = np.delete(data_frame.to_numpy(), [0,2, 13], axis=1)
        
        # Delete any matches with IDs not specificied in self.ids
        if self.use_IDs:
            mask = np.isin(input_matrix[:, 0], self.ids)  
            input_matrix = input_matrix[mask, :]
        
        # Delete match ID since we know it has to be one of specified IDs
        input_matrix = np.delete(input_matrix, 0, axis=1)
        
        _, p1_valid = self.deckDataParser.parse_batch(input_matrix[:, 2:10])
        _, p2_valid = self.deckDataParser.parse_batch(input_matrix[:, 12:20])
                
        both_valid = p1_valid & p2_valid
                
        # Filter everything to the rows where both decks were valid
        player_one_deck_matrix = input_matrix[:, 2:10][both_valid[p1_valid]]
        player_two_deck_matrix = input_matrix[:, 12:20][both_valid[p2_valid]]
        
        # Take the crown count out of the matrix
        # Put them into a output vector where each row is [count of player 1,  count of player 2]
        output_matrix = np.column_stack([input_matrix[:, 1], input_matrix[:, 11]])[both_valid]

        # Grab the 16 raw card IDs (8 for P1, 8 for P2) and crown counts
        card_ids_matrix = np.column_stack([player_one_deck_matrix, player_two_deck_matrix])[both_valid]
        print(output_matrix)
        clean_X_matrix = card_ids_matrix.astype(np.int32)
        clean_Y_matrix = output_matrix.astype(np.float32)

        print(f"Parsed Input: {clean_X_matrix.shape}, Parsed Output: {clean_Y_matrix.shape}")
        return (clean_X_matrix, clean_Y_matrix)

    def parse_data(self, input_name, output_name):
        if self.OneHot:
            X_memmap = np.memmap(input_name, dtype=np.int32, mode='w+', shape=(self.n, self.m))
            y_memmap = np.memmap(output_name, dtype=np.float32, mode='w+', shape=(self.n, 2))
        else:
            X_memmap = np.memmap(input_name, dtype=np.float32, mode='w+', shape=(self.n, self.m))
            y_memmap = np.memmap(output_name, dtype=np.float32, mode='w+', shape=(self.n, 2))

        os.chdir(self.folder_path)
        curr = 0
        for i in range(0, len(self.file_names)):
            if self.OneHot:
                input_matrix, output_matrix = self.return_data_per_file_for_IDs(i)
            else: 
                input_matrix, output_matrix = self.return_data_per_file(i)
            num_of_matches = int(input_matrix.shape[0])
            end_index = curr + num_of_matches
            print(f"{curr}, {end_index}")
            X_memmap[curr:end_index, :] = input_matrix
            y_memmap[curr:end_index, :] = output_matrix

            curr = end_index
        X_memmap.flush()
        y_memmap.flush() 
        os.chdir('..')
        