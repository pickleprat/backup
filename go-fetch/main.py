import requests

URL : str = "https://www.microsoft.com/en-us/events/category/microsoft-virtual-training-days?filters=topic%3Adata-and-analytics%2Cdelivery-language%3Aenglish&scenario=mvtd"

response = requests.get(URL)

print(response.status_code)
print(response)