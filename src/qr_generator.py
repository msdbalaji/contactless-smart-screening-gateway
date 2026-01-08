"""
QR Code Generator for Smart Gateway Testing
Generates a sample QR with vaccination details.
"""

import qrcode

data = """EmployeeID: EMP001
Name: John Doe
Vaccination Status: Fully Vaccinated
Dose 1: 2023-01-15
Dose 2: 2023-02-15
"""

img = qrcode.make(data)
img.save("sample_qr.png")
print("Sample QR saved as sample_qr.png")
