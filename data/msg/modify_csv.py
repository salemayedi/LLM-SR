import csv
SR_PROMPT = 'aa'



CSV_FILE, CSV_FILE_output = 'train_original.csv', 'train.csv'  

def reorder_columns(input_file, output_file):
    # Read the original data
    with open(input_file, 'r', newline='') as csvfile:
        reader = csv.reader(csvfile)
        data = list(reader)
    import pdb; pdb.set_trace()
    if not data:
        print("The CSV file is empty.")
        return
    
    # Reorder columns: move first column to last
    reordered_data = []
    for row in data:
        if row:  # skip empty rows
            reordered_row = row[2:] + [row[1]]
            reordered_data.append(reordered_row)
    import pdb; pdb.set_trace()
    # Write the reordered data back to the same file
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(reordered_data)
    

# Execute the function
reorder_columns(CSV_FILE, CSV_FILE_output)





import requests
def deepseek_query(prompt):
    api_url = "https://api.deepseek.com/v1/chat/completions"
    headers = {"Authorization": "Bearer YOUR_API_KEY"}  # key 
    data = {
        "model": "deepseek-v3",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3  # Lower = more deterministic (better for SR)
    }
    response = requests.post(api_url, json=data, headers=headers).json()
    return response['choices'][0]['message']['content']


from sympy import parse_expr

equation = parse_expr(deepseek_query(SR_PROMPT).split("=")[1].strip())