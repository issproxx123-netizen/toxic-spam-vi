"""Minh họa vector riêng của CommentLens. Tất cả hình được dựng và hiển thị ngoại tuyến."""
from base64 import b64encode

INK = "#102f37"


def svg_uri(content, view="0 0 24 24"):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}">{content}</svg>'
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()


def skyline():
    # Các lớp nhà thấp, hàng cây, chợ Bến Thành và hai tòa tháp bên sông.
    distant = []
    for i, h in enumerate([12, 25, 32, 48, 36, 41, 63, 50, 74, 87, 62, 71, 68, 40,
                           56, 75, 95, 61, 51, 62, 48, 69, 38, 54, 45, 23, 32, 15]):
        x = 28 + 20*i
        distant.append(f'<path fill="{["#b3ded6","#c6e9e2","#a9d9d2"][i%3]}" '
                       f'd="M{x} 187v-{h}h22v{h}Z"/>')
        if i%2:
            distant.append(f'<path fill="url(#dots)" d="M{x+4} 187v-{h-4}h14v{h-4}Z"/>')
    town = []
    for x, y, w, paint in [(120,141,26,"#ffb367"), (147,130,25,"#ffdf96"), (174,149,32,"#f78f6d"),
                            (392,137,30,"#ffe4a6"), (420,155,22,"#f48765"), (510,137,26,"#ffdf96"),
                            (536,150,28,"#f38862"), (562,159,20,"#fff4cb")]:
        town.append(f"""<g transform="translate({x} {y})">
        <path fill="{paint}" d="M0 55V0H{w}V55Z"/>
        <path fill="#fffbee" d="M-2 0h{w+4}l-2 -5H0Z"/>
        <path fill="url(#shutter)" d="M3 5H{w-3}V52H3Z"/>
        <path d="M0 17h{w}M0 33h{w}"/></g>""")
    trees = []
    for i, x in enumerate([21,42,61,81,99,115,153,180,199,215,240,361,388,412,437,500,520,551,580,605,621]):
        s = [.63, .97, .73, 1.2][i%4]
        trees.append(f"""<g transform="translate({x} 192) scale({s})">
        <path fill="{['#13957a','#86ccb0','#61b89d'][i%3]}" d="M-15-17Q-24-31-12-34C-15-57 10-55 10-39Q23-36 15-23Q23-7 1-8Q-16-6-15-17Z"/>
        <path fill="none" d="M0 0V-36M-8-29L0-21L9-30M0-12L-10-20" stroke-width="2"/></g>""")
    return svg_uri(f"""
    <defs>
      <pattern id="dots" width="6" height="8" patternUnits="userSpaceOnUse"><path fill="#e4f6ee" d="M0 1h3v4H0Z"/></pattern>
      <pattern id="strips" width="5" height="6" patternUnits="userSpaceOnUse"><path fill="#158978" d="M0 0h4v5H0Z"/></pattern>
      <pattern id="shutter" width="10" height="16" patternUnits="userSpaceOnUse"><path fill="{INK}" d="M3 6h5v8H3Z"/></pattern>
      <pattern id="tiles" width="6" height="6" patternUnits="userSpaceOnUse"><path fill="none" stroke="#ad4d34" stroke-width=".85" d="M0 5h6M2 0v5"/></pattern>
      <clipPath id="bank"><path d="M0 0H650V215H0Z"/></clipPath>
    </defs>
    <g clip-path="url(#bank)">
    <circle cx="339" cy="107" r="72" fill="#ffcd5c"/>
    <g fill="white">
      <path d="M215 88q3-8 17-8 1-16 17-14 9-22 31-15 11 2 16 18 19-2 21 13 24 0 26 6Z"/>
      <path d="M454 109q5-9 18-8 6-17 21-12 4-12 19-12 19 0 22 18 13-2 20 10 14-1 17 4Z"/>
      <path d="M16 131q4-6 20-7 2-16 15-14 11-22 28-3 18-2 21 16 11-1 19 8Z"/>
    </g>
    {''.join(distant)}
    <g stroke="{INK}" stroke-width="1.55" stroke-linejoin="round" stroke-linecap="round">
      <g fill="none" stroke-width="2.3">
        <path d="M226 45q9-1 12 4 2-7 11-10M246 31q6-2 9 3 1-5 7-7M527 55q7-1 10 4 2-6 10-7M549 45q5 0 7 4 2-4 7-5"/>
      </g>
      <g fill="#77c8bc">
        <path d="M321 178V110h32v68ZM350 180V93h26v87M448 187v-71h27v71M490 179v-65h21v65"/>
        <path fill="url(#dots)" d="M324 180v-66h26v66M354 179V98h19v81M453 180v-59h20v59M494 178v-60h13v60" stroke="none"/>
      </g>
      <g transform="translate(385 0)">
        <path d="M0 190V83h8V56h7V36h9v20h7v25h8v109" fill="#effbf6"/>
        <path d="M18 35V12h2v23m-1-23V4"/>
        <path d="M16 38h7v130h-7ZM8 57h6v117H8ZM0 85h6v89H0ZM25 59h6v106h-6ZM33 84h6v100h-6Z" fill="url(#strips)" stroke-width=".8"/>
        <path d="M23 36l4 5v14h-4Zm8 20 4 5v20h-4Zm8 25 6 6v81h-6Z" fill="{INK}"/>
      </g>
      <g>
        <path fill="#92d6ce" d="M209 174Q197 89 214 58L230 65Q239 103 232 174Z"/>
        <path d="M217 60Q212 112 217 166M226 65Q232 122 225 171M205 115l29 2M206 132l27 2" fill="none"/>
        <path fill="#fff9e9" d="M208 98Q182 90 188 86q15-5 37 9l-2 5Z"/>
        <path fill="{INK}" d="M191 89l13 10 11 1Z"/>
      </g>
      {''.join(town)}
      <g>
        <path d="M196 154H386V195H196Z" fill="#fce8b7"/>
        <path d="M189 155l18-24h163l21 24Z" fill="#fb8658"/>
        <path d="M189 155l18-24h163l21 24Z" fill="url(#tiles)"/>
        <path d="M191 155h198v4H191ZM206 131v-4h165v4Z" fill="#fff8db"/>
        <path fill="url(#shutter)" d="M204 164h173v25H204Z"/>
        <path d="M255 193v-41l10-6v-37h46v37l10 6v41" fill="#fff3cc"/>
        <path fill="#fe885a" d="M258 111q13-11 18-22h24q6 13 19 22Z"/>
        <path d="M274 89h28m-39 22h51v4h-51Z" fill="#fff8df"/>
        <path d="M288 88V69" stroke-width="1.4"/>
        <path d="M289 70q9-4 20 0v11q-8-4-20 0Z" stroke="none" fill="#e94c3e"/>
        <path d="m298 71 1 3h3l-2.5 1.7 1 2.8-2.5-1.8-2.5 1.8.9-2.8-2.4-1.7h3Z" stroke="none" fill="#ffe688"/>
        <circle cx="288" cy="130" r="11" fill="white"/><path d="M288 123v7l6 3" fill="none" stroke-width="2.2"/>
        <path fill="#ffac60" d="M253 154l16-10h38l16 10Z"/>
        <path fill="{INK}" d="M272 193v-11a16 16 0 0 1 32 0v11ZM260 173h5v15h-5Zm51 0h5v15h-5Z"/>
        <path fill="none" d="M259 155v13m58-13v13M269 192v-10a19 19 0 0 1 38 0v10"/>
        <path stroke="#fce8b7" stroke-width="1" d="M276 181h24m-12-12v21m-11-15 11 6 10-7"/>
      </g>
      {''.join(trees)}
      <path fill="#fbfbef" d="M4 189h635l10 5H0Z"/>
      <path d="M0 194h650l-64 8 42 6-54 7H64l-36-7 51-6Z" fill="#91dacf" stroke="none"/>
      <path d="M16 199h48m6 0h23m-54 8h55m20-4h38m27 4h49m8 0h62m-32-8h101m-38 8h64m96 1h44m15-8h73m-29 8h45" stroke="#fff" stroke-width="2"/>
      <path d="M98 201h15m40 6h20m132-1h12m62-7h24m-4 9h43m85-8h12m-41 11h15" stroke="#258f83"/>
      <g transform="translate(420 165)">
        <path d="M2 28h105l-17 12H14Z" fill="#fff7e4"/>
        <path d="M9 34h90l-9 6H14Z" fill="#fc7c54"/>
        <path d="M15 28V14h58l12 14Z" fill="#fffdf2"/>
        <path d="M22 19h7v5h-7Zm13 0h7v5h-7Zm13 0h7v5h-7Zm13 0h7v5h-7ZM38 13V6h19l5 7Z" fill="{INK}"/>
        <path d="M46 6V0M12 14h64"/>
      </g>
    </g>
    <g stroke="{INK}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round">
      <g transform="translate(70 39) rotate(-9 50 32)">
        <path d="M6 26Q6 6 27 6H83Q105 6 105 26V49Q105 68 84 68H79L84 85 57 68H27Q6 68 6 49Z" fill="{INK}"/>
        <path d="M2 22Q2 2 23 2H79Q101 2 101 22V45Q101 64 80 64H75L80 81 53 64H23Q2 64 2 45Z" fill="#00a67e"/>
        <g fill="#fff" stroke="none"><circle cx="30" cy="33" r="6"/><circle cx="52" cy="33" r="6"/><circle cx="74" cy="33" r="6"/></g>
        <path d="M-7 12l-10-10M7-5 3-15M-12 26l-12-2" fill="none"/>
      </g>
      <g transform="translate(441 33) rotate(9 34 28)">
        <path fill="{INK}" d="M6 29a23 23 0 0 1 23-23h23a23 23 0 0 1 23 23v7a23 23 0 0 1-23 23H35L17 71l2-14A23 23 0 0 1 6 36Z"/>
        <path fill="white" d="M3 25A23 23 0 0 1 26 2h23a23 23 0 0 1 23 23v7a23 23 0 0 1-23 23H32L14 67l2-14A23 23 0 0 1 3 32Z"/>
        <path fill="#ff785c" stroke-width="2" d="M37 43C5 22 30 9 37 22 45 8 69 22 37 43Z"/>
      </g>
      <g transform="translate(555 85) rotate(-8)">
        <path fill="#ffcc5d" d="M0 10Q0 0 11 0H45Q55 0 55 11V29Q55 40 45 40H28L14 50V40H11Q0 40 0 29Z"/>
        <path fill="none" stroke-width="4" d="M17 20l7 7L39 13"/>
      </g>
    </g></g>""", "0 0 650 215")

def avatar(index):
    backgrounds = ("#ffd77b", "#ffc6af", "#c5dafb")
    skin = ("#ffcfaa", "#f4aa78", "#ffe0bd")[index]
    shirt = ("#039778", "#fff7e1", "#ff865d")[index]
    hair = (
        'M16 30Q5 31 11 16Q12 4 24 6Q40 3 39 23Q45 34 31 33L26 22Z',
        'M13 25Q8 19 13 13Q10 8 18 10Q19 4 26 8Q32 3 35 10Q44 11 37 20L35 26Z',
        'M12 28Q4 22 9 16Q5 8 14 6Q20 2 24 10Q37 9 38 21L35 29Z'
    )[index]
    fringe = ('M13 21Q11 9 24 10Q36 9 36 20Q27 19 25 13Q22 20 13 21Z',
              'M14 22L15 13L34 11L35 17Q29 15 25 17Q21 14 17 18L17 22Z',
              'M15 24Q9 12 23 10Q34 8 36 18Q27 19 20 15L17 24Z')[index]
    face = ('M21 28q4 5 8-1', 'M21 29q3-3 7-1M19 19l3 1m5 0 3-2', 'M22 28q3 3 6 0')[index]
    glasses = ('<circle cx="20" cy="23" r="4"/><circle cx="30" cy="23" r="4"/><path d="M24 23h2"/>' if index == 2 else '')
    return svg_uri(f"""
    <circle cx="24" cy="24" r="24" fill="{backgrounds[index]}"/>
    <clipPath id="crop"><circle cx="24" cy="24" r="24"/></clipPath>
    <g clip-path="url(#crop)" stroke="{INK}" stroke-width="1.45" stroke-linejoin="round" stroke-linecap="round">
      <path fill="{INK}" d="{hair}"/>
      <path fill="{shirt}" d="M7 51Q7 35 24 35Q41 34 42 51Z"/>
      <path fill="{skin}" d="M20 30l-1 6q5 8 11 0l-2-6Z"/>
      <path fill="{skin}" d="M15 21Q14 10 25 10Q35 10 35 23Q37 33 27 34Q19 34 16 28Q10 27 12 23Z"/>
      <path fill="{INK}" d="{fringe}"/>
      <path fill="none" d="M21 22v1M30 22v1M25 23l1 2h-1M15 44l1 5M34 44l-1 5{face}"/>
      <g fill="none" stroke-width="1">{glasses}</g>
    </g>""", "0 0 48 48")
