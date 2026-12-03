import zipfile,xml.etree.ElementTree as E,pathlib
p=r'C:\Users\jasir\Downloads\conference_paper\ICSACS_2026_Research_Paper_Title_Formatting_Fixed.docx';z=zipfile.ZipFile(p);root=E.fromstring(z.read('word/document.xml'));ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
for e in root.find('w:body',ns):
 if e.tag.endswith('}p'):
  s=''.join(t.text or '' for t in e.findall('.//w:t',ns))
  if s.strip():print(s)
 elif e.tag.endswith('}tbl'):
  print('[TABLE]')
  for tr in e.findall('w:tr',ns): print(' | '.join(''.join(t.text or '' for t in c.findall('.//w:t',ns)) for c in tr.findall('w:tc',ns)))
for n in z.namelist():
 if n.startswith('word/media/'):pathlib.Path('tmp/latest_'+n.split('/')[-1]).write_bytes(z.read(n));print('MEDIA',n,len(z.read(n)))
