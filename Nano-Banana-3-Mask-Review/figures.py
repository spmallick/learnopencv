"""Plot measured masks on their source grid. Never decode the presentation JPEGs."""
from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib
import numpy as np
from masks import PAIRS, POINTS, read, select, area, box, ring_control

NAVY, MINT, HOT, YELLOW, WHITE = '#102439', '#54f1ce', '#ff855c', '#ffdf67', '#f7fbfc'
FONTS = Path(matplotlib.get_data_path())/'fonts'/'ttf'
def text(im, xy, s, size=30, color=WHITE, bold=True, anchor='la'):
    path = FONTS/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    ImageDraw.Draw(im).text(xy, s, fill=color, font=ImageFont.truetype(str(path),size), anchor=anchor)


def view(a, mask=None, target=None, markers=(), stray=None, fill=MINT):
    """Tint a binary mask. All coordinates are on the original input grid."""
    photo=Image.fromarray(a[:,:,::-1])
    if mask is not None:
        photo=Image.composite(Image.new("RGB",photo.size,fill),photo,Image.fromarray(mask.astype('uint8')*183))
    draw=ImageDraw.Draw(photo)
    if target is not None:
        x,y,w,h=box(target)
        rect=x,y,x+w-1,y+h-1
        draw.rectangle(rect,outline=NAVY,width=9)
        draw.rectangle((x+2,y+2,x+w-3,y+h-3),outline=fill,width=5)
    if stray is not None:
        for y,x in zip(*np.where(stray)):
            for r,color,width in [(14,NAVY,6),(12,YELLOW,4)]:
                draw.ellipse((x-r,y-r,x+r,y+r),outline=color,width=width)
    for x,y in markers:
        draw.ellipse((x-9,y-9,x+9,y+9),fill=YELLOW,outline=NAVY,width=3)
    return photo


def sheet(views, titles, notes, width=716, zoom=False, colors=None):
    w,h=views[0].size
    height=round(width*h/w)
    out=Image.new("RGB",((width+20)*len(views)+20, height+148),NAVY)
    for j,(v,t,note) in enumerate(zip(views,titles,notes,strict=True)):
        x=20+j*(width+20)
        text(out,(x,19),t,29,colors[j] if colors else MINT)
        out.paste(v.resize((width,height),Image.Resampling.NEAREST if zoom else Image.Resampling.LANCZOS),(x,72))
        text(out,(x,height+92),note,23,WHITE,False)
    return out


def labels(image):
    d=ImageDraw.Draw(image)
    for i,((x,y),(u,v)) in enumerate(PAIRS,1):
        cx=(x+u)//2
        cy=111 if i<=4 else 524
        for a,b in [(x,y),(u,v)]:
            d.ellipse((a-7,b-7,a+7,b+7),fill=YELLOW,outline=NAVY,width=2)
        d.ellipse((cx-18,cy-18,cx+18,cy+18),fill=WHITE,outline=NAVY,width=2)
        text(image,(cx,cy),str(i),21,NAVY,True,'mm')
    return image


def details(photo, ids):
    masks=select(ids,PAIRS[3])["masks"]
    raw, pair=masks['raw'],masks['pair']
    def note(m):
        x,y,w,h=box(m)
        return f'{area(m):,} pixels    /    Box {w} × {h}'
    yield '01-seven-pixels',sheet(
        [view(photo,raw,raw,stray=raw & ~pair,fill=HOT),view(photo,pair,pair)],
        ['Log 4   /   Full decoded ID','Log 4   /   Two marked pieces'],[note(raw),note(pair)],colors=[HOT,MINT])
    mapped=read('response.png')
    mapped=cv2.resize(mapped,(photo.shape[1],photo.shape[0]),interpolation=cv2.INTER_NEAREST_EXACT)
    yield '02-source-and-map',sheet([labels(view(photo)),labels(view(mapped))],
        ['Input with review points','Nano Banana 3 response'],
        ['Two marks on each of ten log ends','Same markers added after inference'])
    masks=select(ids,PAIRS[4])['masks']
    stops=(0,386,686,795)
    vs=[view(photo,masks[k],markers=PAIRS[4],fill=color).crop(stops)
        for k,color in [('largest',HOT),('minimum','#d5ff3e'),('pair',MINT)]]
    yield '03-log-five',sheet(vs,['Largest only','At least 100 pixels','Two points'],
        ['Misses both marks','Keeps other logs too','Both pieces of log 5'],504,colors=[HOT,"#d5ff3e",MINT])
    pieces=select(ids,PAIRS[7])['masks']['pair']
    crop=(445,481,586,617)
    clean=view(photo).crop(crop)
    edge=pieces & ~cv2.erode(pieces.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
    marked=np.asarray(view(photo)).copy()
    marked[edge]=[50,255,202]
    yield '04-inspect-boundary',sheet([clean,Image.fromarray(marked).crop(crop),
        Image.fromarray(pieces.astype('uint8')*255).convert('RGB').crop(crop)],
        ['Log 8   /   Photo','Selected boundary','Candidate mask'],
        ['Follow the twig at the top','Inspect the broken edge','The gap stays open'],474,True)
    original,pred,ref=ring_control()
    diff=np.full(original.shape,(26,47,66),np.uint8)
    diff[pred & ref]=[136,160,174]
    diff[pred & ~ref]=[255,124,83]
    diff[ref & ~pred]=[92,254,215]
    # Find a crop containing both types of mistakes, without changing the data.
    added=cv2.boxFilter((pred & ~ref).astype('uint8'),cv2.CV_32S,(32,24),normalize=False)
    missed=cv2.boxFilter((ref & ~pred).astype('uint8'),cv2.CV_32S,(32,24),normalize=False)
    # Pillow 13.1 needs native Python integers for the crop coordinates.
    v, u = map(int, np.unravel_index(np.argmax(added * missed), added.shape))
    r=(u-16,v-12,u+16,v+12)
    assert added[v,u]==3 and missed[v,u]==9
    whole=view(original).crop((116,39,1036,729))
    ImageDraw.Draw(whole).rectangle((r[0]-116,r[1]-39,r[2]-116,r[3]-39),outline=NAVY,width=5)
    yield '05-ring-control',sheet([whole,Image.fromarray(diff).crop(r),
        Image.fromarray(ref.astype('uint8')*255).convert('RGB').crop((116,39,1036,729))],
        ['Synthetic input','Errors in the detail','Exact visible mask'],
        ['Box marks the detail','3 extra, 9 missed in this crop','Two arcs, one annotation'],506,True)


def colored(pixels, ids):
    """Palette for display only. Use the integer arrays for measurement."""
    hues = (np.arange(256) * 67 + 9) % 180
    hsv = np.array([hues, np.full(256, 196), np.full(256, 255)], np.uint8).T
    palette = cv2.cvtColor(hsv.reshape(1, 256, 3), cv2.COLOR_HSV2RGB)[0]
    image = pixels[:, :, ::-1].copy()
    m = ids != 0
    image[m] = image[m] * .29 + palette[ids[m]] * .71
    return Image.fromarray(image)


def figures(batch, controls):
    from batch import read_pixels
    def original(i):
        return read_pixels(batch.images[i]["source"])

    street = original(1)
    people = batch.maps["instances"]
    bag = batch.maps["referring"] != 0
    both = (people != 0) & bag
    masks = colored(street, people)
    masks = Image.composite(Image.new('RGB', masks.size, YELLOW), masks,
                            Image.fromarray(bag.astype('uint8') * 232))
    x, y, w, h = box(bag)
    ImageDraw.Draw(masks).rectangle((x, y, x+w-1, y+h-1), outline=YELLOW, width=4)
    yield '01-street', sheet([view(street), masks],
        ['Jaipur   /   One photograph', 'Two prompts   /   14 proposals'],
        ['Find the passenger’s red and blue bag', '13 person masks and 1 bag mask in yellow'], 790)
    # Each cutout retains the full frame. The fainter source shows what was left out.
    im = Image.new("RGB", (1512, 774), NAVY)
    for i, task, left, label, note in [
        (2, 'bicycle', 24, 'Bicycle   /   Category 3', 'Look between the spokes'),
        (3, 'hair', 974, 'Person   /   Category 1', 'Inspect fine edges around the hair')]:
        pic = original(i)
        mask = batch.maps[task] > 0
        img = Image.composite(view(pic), Image.new('RGB', (pic.shape[1], pic.shape[0]), '#2c4558'),
                              Image.fromarray(mask.astype(np.uint8) * 255))
        img = img.resize((round(608*img.width/img.height), 608), Image.Resampling.LANCZOS)
        text(im, (left, 22), label, 30, MINT)
        im.paste(img, (left, 81))
        text(im, (left, 711), note, 25, WHITE, False)
    yield '02-alpha', im
    crop = (339, 343, 561, 545)
    conflict = np.asarray(view(street)).copy()
    conflict[people != 0] = [81, 225, 202]
    conflict[bag] = [255, 216, 87]
    conflict[both] = [255, 43, 76]
    detail = np.full_like(conflict, [31, 52, 70])
    detail[bag] = [98, 121, 143]
    detail[both] = [255, 63, 94]
    yield '03-conflict', sheet([view(street).crop(crop), Image.fromarray(conflict).crop(crop),
                                 Image.fromarray(detail).crop(crop)],
        ['Original detail', 'Person and bag', 'Shared pixels'],
        ['Where does the bag end?', 'Mint and yellow masks', f'{area(both)} pixels in red'], 490, True)

    # Demonstrate one automatic correction with independent disk geometry.
    board = original(5)
    disk = next(a for a in batch.items if a.id == 111)
    exact = next(a for a in controls.items if a.id == disk.id)
    def dimensions(item):
        x, y, w, h = box(item.mask)
        return f'Box {w} × {h} pixels'
    yield '04-counters', sheet([colored(board, batch.maps['dense']),
         view(board, disk.mask, disk.mask, fill=HOT), view(board, exact.mask, exact.mask)],
         ['36 center labels', 'Proposal 111', 'Geometry reference'],
         ['One ID at each center', dimensions(disk), dimensions(exact)], 488, colors=[MINT,HOT,MINT])
    old = dict(details(original(4), batch.maps['logs_split']))
    for a,b in [('05-woodpile','02-source-and-map'), ('06-seven-pixels','01-seven-pixels'),
                ('07-log-five','03-log-five'), ('08-ring-control','05-ring-control')]:
        yield a, old[b]
    hero = Image.new('RGB', (1200, 630), NAVY)
    preview = colored(board, batch.maps['dense']).resize((580,580), Image.Resampling.LANCZOS)
    hero.paste(preview, (595,25))
    text(hero, (46, 50), 'LearnOpenCV', 28)
    text(hero, (46, 149), 'IMAGE SEGMENTATION    /    PART 2', 22, MINT)
    for y, line in zip([211,292,373], ['Nano Banana 3','for Automatic','Annotation']):
        text(hero, (42,y), line, 59)
    text(hero, (46, 526), 'From images to COCO labels', 30, MINT, False)
    yield 'featured', hero


def make_figures(batch, controls, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    paths = []
    for name, im in figures(batch, controls):
        path = folder / (name + '.jpg')
        im.save(path, quality=94, subsampling=0)
        paths.append(path)
    return paths
