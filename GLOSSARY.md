# 杀戮尖塔 1 中英文对照表（Glossary）

> 本表用于统一本工作区所有结论中的名称写法。**强制规则见第 1 节，先读再用。**

数据来源：`truth/game/desktop-1.0.jar` 内 `localization/eng/*.json` 与 `localization/zhs/*.json`，即游戏自带的英文／简体中文官方词条。中文名以游戏简中为准，不使用民间译名或自行翻译。

## 1. 强制规则（每轮结论必须遵守）

1. **适用范围**：本工作区每一轮回答、结论、报告（含 `audit/`）、计划与状态文档（`AGENTS.md`、`PROGRESS.md`、`OPERATIONS.md`）以及提交说明中，凡是出现《杀戮尖塔 1》的怪物、遗物或卡牌名称，一律按本表换成简体中文。
2. **替换口径**：以本表「英文」列的显示名为准（忽略大小写、多余空格与连字符差异），替换为「中文」列。例：`Footwork` → 灵动步法；`Catalyst` → 催化剂；`Well-Laid Plans` / `Well Laid Plans` → 计划妥当；`The Champ` → 第一勇士。
3. **书写要求**：中文名直接写中文，不再附英文原名；不得音译、缩写或自造译名。怪物在同一句中多次出现时仍统一使用本表中文名。
4. **代码标识符例外**：当名称作为代码标识符、文件路径、日志原文、JSON 键或提交内容出现时，用反引号保留原文（如 `footwork`、`CARD_FACTS`），但同一句的叙述性名称仍必须是中文。
5. **未收录名称**：先查本表；若确无对应条目，先联网／查档核实官方简中译名并**补录到本表**，再使用，不得凭记忆翻译。
6. **不在本表范围内的词**：状态／关键词／能力（如 Vulnerable、Poison、Strength）、事件、药水和角色名不属于怪物／遗物／卡牌三类，暂不强改；如需纳入，先扩充本表再执行。
7. **自检**：输出结论前按第 1–3 条检查一遍，发现英文怪物／遗物／卡牌名必须替换后再输出。

## 2. 怪物（Monsters，72 条）

| 英文 ID | 英文显示名 | 中文名 |
|---|---|---|
| `AcidSlime_L` | Acid Slime (L) | 酸液史莱姆（大） |
| `AcidSlime_M` | Acid Slime (M) | 酸液史莱姆（中） |
| `AcidSlime_S` | Acid Slime (S) | 酸液史莱姆（小） |
| `Apology Slime` | Apology Slime | 抱歉史莱姆 |
| `AwakenedOne` | Awakened One | 觉醒者 |
| `BanditBear` | Bear | 熊 |
| `BookOfStabbing` | Book of Stabbing | 扎人的书 |
| `BronzeAutomaton` | Bronze Automaton | 铜制机械人偶 |
| `Byrd` | Byrd | 异鸟 |
| `Centurion` | Centurion | 百夫长 |
| `Chosen` | Chosen | 被拣选者 |
| `CorruptHeart` | Corrupt Heart | 腐化之心 |
| `Cultist` | Cultist | 邪教徒 |
| `Dagger` | Dagger | 匕首 |
| `Darkling` | Darkling | 小黑 |
| `Deca` | Deca | 八体 |
| `Donu` | Donu | 甜圈 |
| `Exploder` | Exploder | 爆炸机 |
| `GremlinFat` | Fat Gremlin | 胖地精 |
| `FireOrb` | Fire Orb | 烈焰球 |
| `FlameBruiser` | Flame Bruiser | 烈焰蛮汉 |
| `FungiBeast` | Fungi Beast | 真菌兽 |
| `GiantHead` | Giant Head | 大脑袋 |
| `GremlinLeader` | Gremlin Leader | 地精首领 |
| `GremlinNob` | Gremlin Nob | 地精大块头 |
| `GremlinWizard` | Gremlin Wizard | 地精法师 |
| `Hexaghost` | Hexaghost | 六火亡魂 |
| `HexaghostBody` | HexaghostBody | —（游戏内无独立译名） |
| `HexaghostOrb` | HexaghostOrb | —（游戏内无独立译名） |
| `JawWorm` | Jaw Worm | 大颚虫 |
| `Lagavulin` | Lagavulin | 乐加维林 |
| `Looter` | Looter | 抢劫的 |
| `FuzzyLouseDefensive` | Louse | 虱虫 |
| `FuzzyLouseNormal` | Louse | 虱虫 |
| `GremlinWarrior` | Mad Gremlin | 火大地精 |
| `Mugger` | Mugger | 打劫的 |
| `Healer` | Mystic | 神秘术士 |
| `Nemesis` | Nemesis | 天罚 |
| `BronzeOrb` | Orb | 铜球 |
| `Orb Walker` | Orb Walker | 圆球行者 |
| `BanditChild` | Pointy | 尖尖 |
| `Puppeteer` | Puppeteer | 人偶师 |
| `Reptomancer` | Reptomancer | 拜蛇术士 |
| `Repulsor` | Repulsor | 反冲机 |
| `BanditLeader` | Romeo | 罗密欧 |
| `Sentry` | Sentry | 哨卫 |
| `Shelled Parasite` | Shelled Parasite | 带壳寄生怪 |
| `GremlinTsundere` | Shield Gremlin | 持盾地精 |
| `SlaverBlue` | Slaver | 奴隶贩子 |
| `SlaverRed` | Slaver | 奴隶贩子 |
| `SlimeBoss` | Slime Boss | 史莱姆老大 |
| `SnakePlant` | Snake Plant | 蛇花 |
| `GremlinThief` | Sneaky Gremlin | 卑鄙地精 |
| `Snecko` | Snecko | 异蛇 |
| `SphericGuardian` | Spheric Guardian | 圆球守护者 |
| `SpikeSlime_L` | Spike Slime (L) | 尖刺史莱姆（大） |
| `SpikeSlime_M` | Spike Slime (M) | 尖刺史莱姆（中） |
| `SpikeSlime_S` | Spike Slime (S) | 尖刺史莱姆（小） |
| `Spiker` | Spiker | 钉刺机 |
| `Serpent` | Spire Growth | 塔内增生组织 |
| `SpireShield` | Spire Shield | 高塔之盾 |
| `SpireSpear` | Spire Spear | 高塔之矛 |
| `SlaverBoss` | Taskmaster | 奴隶头子 |
| `Champ` | The Champ | 第一勇士 |
| `TheCollector` | The Collector | 收藏家 |
| `TheGuardian` | The Guardian | 守护者 |
| `Maw` | The Maw | 巨口 |
| `TheGuardianOrb` | TheGuardianOrb | —（游戏内无独立译名） |
| `TimeEater` | Time Eater | 时间吞噬者 |
| `TorchHead` | Torch Head | 火炬头 |
| `Transient` | Transient | 倏忽魔 |
| `WrithingMass` | Writhing Mass | 扭曲团块 |

## 3. 遗物（Relics，195 条）

| 英文 | 中文 |
|---|---|
|  | 测试遗物 1 |
|  | 测试遗物 2 |
|  | 测试遗物 3 |
|  | 测试遗物 4 |
|  | 测试遗物 5 |
|  | 测试遗物 6 |
|  | 测试遗物 7 |
|  | 测试遗物 8 |
| Akabeko | 赤牛 |
| Anchor | 锚 |
| Ancient Tea Set | 古茶具套装 |
| Art of War | 孙子兵法 |
| Astrolabe | 星盘 |
| Bag of Marbles | 弹珠袋 |
| Bag of Preparation | 准备背包 |
| Bird-Faced Urn | 鸟面瓮 |
| Black Blood | 黑暗之血 |
| Black Star | 黑星 |
| Blood Vial | 小血瓶 |
| Bloody Idol | 鲜血神像 |
| Blue Candle | 蓝蜡烛 |
| Bottled Flame | 瓶装火焰 |
| Bottled Lightning | 瓶装闪电 |
| Bottled Tornado | 瓶装旋风 |
| Brimstone | 硫磺 |
| Bronze Scales | 铜制鳞片 |
| Burning Blood | 燃烧之血 |
| Busted Crown | 破碎金冠 |
| Calipers | 外卡钳 |
| Calling Bell | 召唤铃铛 |
| Captain's Wheel | 舵盘 |
| Cauldron | 大锅 |
| Centennial Puzzle | 百年积木 |
| Ceramic Fish | 陶瓷小鱼 |
| Chameleon Ring | 变色龙戒指 |
| Champion Belt | 冠军腰带 |
| Charon's Ashes | 卡戎之灰 |
| Chemical X | 化学物X |
| Circlet | 头环 |
| Cloak Clasp | 斗篷扣 |
| Clockwork Souvenir | 齿轮工艺品 |
| Coffee Dripper | 咖啡滤杯 |
| Cracked Core | 破损核心 |
| Cultist Headpiece | 邪教徒头套 |
| Cursed Key | 诅咒钥匙 |
| Damaru | 手摇鼓 |
| Darkstone Periapt | 黑石护符 |
| Data Disk | 数据磁盘 |
| Dead Branch | 枯木树枝 |
| DEPRECATED Runic Dodecahedron | DEPRECATED符文十二面体 |
| DEPRECATED Yin | 阴 |
| Derp Rock | Derp Rock |
| Discerning Monocle | 鉴识单片眼镜 |
| Dolly's Mirror | 多利之镜 |
| Dream Catcher | 捕梦网 |
| Du-Vu Doll | 毒巫娃娃 |
| Duality | 两仪 |
| Ectoplasm | 灵体外质 |
| Emotion Chip | 情感芯片 |
| Empty Cage | 空鸟笼 |
| Enchiridion | 英雄宝典 |
| Eternal Feather | 永恒羽毛 |
| Face Of Cleric | 牧师的脸 |
| Fossilized Helix | 螺类化石 |
| Frozen Core | 冻结核心 |
| Frozen Egg | 冻结之蛋 |
| Frozen Eye | 冻结之眼 |
| Fusion Hammer | 融合之锤 |
| Gambling Chip | 赌博筹码 |
| Ginger | 生姜 |
| Girya | 壶铃 |
| Gold-Plated Cables | 镀金缆线 |
| Golden Eye | 黄金眼 |
| Golden Idol | 金神像 |
| Gremlin Horn | 地精之角 |
| Gremlin Visage | 地精容貌 |
| Hand Drill | 手钻 |
| Happy Flower | 开心小花 |
| Holy Water | 圣水 |
| Horn Cleat | 船夹板 |
| Hovering Kite | 悬浮风筝 |
| Ice Cream | 冰淇淋 |
| Incense Burner | 香炉 |
| Ink Bottle | 墨水瓶 |
| Inserter | 机械臂 |
| Juzu Bracelet | 佛珠手链 |
| Kunai | 苦无 |
| Lantern | 灯笼 |
| Lee's Waffle | 李家华夫饼 |
| Letter Opener | 开信刀 |
| Living Blade | 活刀刃 |
| Lizard Tail | 蜥蜴尾巴 |
| Magic Flower | 魔法花 |
| Mango | 芒果 |
| Mark of Pain | 痛楚印记 |
| Mark of the Bloom | 绽放印记 |
| Matryoshka | 套娃 |
| Maw Bank | 巨口储蓄罐 |
| Meal Ticket | 餐券 |
| Meat on the Bone | 带骨肉 |
| Medical Kit | 医药箱 |
| Melange | 美琅脂 |
| Membership Card | 会员卡 |
| Mercury Hourglass | 水银沙漏 |
| Molten Egg | 熔火之蛋 |
| Mummified Hand | 干瘪之手 |
| Mutagenic Strength | 突变之力 |
| N'loth's Gift | 恩洛斯的礼物 |
| N'loth's Hungry Face | 恩洛斯的饥饿的脸 |
| Necronomicon | 死灵之书 |
| Neow's Lament | 涅奥的悲恸 |
| Nilry's Codex | 尼利的宝典 |
| Ninja Scroll | 忍术卷轴 |
| Nuclear Battery | 核能电池 |
| Nullstone Periapt | Nullstone Periapt |
| Nunchaku | 双节棍 |
| Odd Mushroom | 奇怪蘑菇 |
| Oddly Smooth Stone | 意外光滑的石头 |
| Old Coin | 古钱币 |
| Omamori | 御守 |
| Orange Pellets | 橙色药丸 |
| Orichalcum | 奥利哈钢 |
| Ornamental Fan | 精致折扇 |
| Orrery | 星系仪 |
| Pandora's Box | 潘多拉的魔盒 |
| Pantograph | 缩放仪 |
| Paper Krane | 纸鹤 |
| Paper Phrog | 纸蛙 |
| Peace Pipe | 宁静烟斗 |
| Pear | 梨子 |
| Pen Nib | 钢笔尖 |
| Philosopher's Stone | 贤者之石 |
| Pocketwatch | 怀表 |
| Potion Belt | 药水腰带 |
| Prayer Wheel | 转经轮 |
| Preserved Insect | 昆虫标本 |
| Prismatic Shard | 棱镜碎片 |
| Pure Water | 至纯之水 |
| Question Card | 问号牌 |
| Red Circlet | 红头环 |
| Red Mask | 红面具 |
| Red Skull | 红头骨 |
| Regal Pillow | 皇家枕头 |
| Ring of the Serpent | 长蛇戒指 |
| Ring of the Snake | 蛇之戒指 |
| Runic Capacitor | 符文电容器 |
| Runic Cube | 符文立方体 |
| Runic Dome | 符文圆顶 |
| Runic Pyramid | 符文金字塔 |
| Sacred Bark | 神圣树皮 |
| Self-Forming Clay | 自成型黏土 |
| Shovel | 铲子 |
| Shuriken | 手里剑 |
| Singing Bowl | 颂钵 |
| Slaver's Collar | 奴隶贩子颈环 |
| Sling of Courage | 勇气投石索 |
| Smiling Mask | 微笑面具 |
| Snecko Eye | 异蛇之眼 |
| Snecko Skull | 异蛇头骨 |
| Sozu | 添水 |
| Spirit Poop | 精灵便便 |
| Ssserpent Head | 蛇的头 |
| Stone Calendar | 历石 |
| Strange Spoon | 奇怪的勺子 |
| Strawberry | 草莓 |
| Strike Dummy | 打击木偶 |
| Sundial | 日晷 |
| Symbiotic Virus | 共生病毒 |
| Teardrop Locket | 泪滴吊坠盒 |
| The Abacus | 算盘 |
| The Boot | 发条靴 |
| The Courier | 送货员 |
| The Specimen | 生物样本 |
| Thread and Needle | 针线 |
| Tingsha | 铜钹 |
| Tiny Chest | 小宝箱 |
| Tiny House | 小屋子 |
| Toolbox | 工具箱 |
| Torii | 鸟居 |
| Tough Bandages | 结实绷带 |
| Toxic Egg | 毒素之蛋 |
| Toy Ornithopter | 玩具扑翼飞机 |
| Tungsten Rod | 钨合金棍 |
| Turnip | 萝卜 |
| Twisted Funnel | 扭曲漏斗 |
| Unceasing Top | 不休陀螺 |
| Vajra | 金刚杵 |
| Velvet Choker | 天鹅绒颈圈 |
| Violet Lotus | 紫色莲花 |
| War Paint | 战纹涂料 |
| Warped Tongs | 弯曲铁钳 |
| Whetstone | 磨刀石 |
| White Beast Statue | 白兽雕像 |
| Wing Boots | 羽翼之靴 |
| Wrist Blade | 袖剑 |

## 4. 卡牌（Cards，423 条）

| 英文 | 中文 |
|---|---|
| A Thousand Cuts | 凌迟 |
| Accuracy | 精准 |
| Acrobatics | 杂技 |
| Adrenaline | 肾上腺素 |
| After Image | 余像 |
| Aggregate | 汇集 |
| Alchemize | 炼制药水 |
| All for One | 万物一心 |
| All-Out Attack | 全力攻击 |
| Allocate | 分配 |
| Alpha | 阿尔法 |
| Amplify | 增幅 |
| Anger | 愤怒 |
| Apotheosis | 神化 |
| Apparition | 灵体 |
| Armaments | 武装 |
| Ascender's Bane | 进阶之灾 |
| Auto-Shields | 自动护盾 |
| Axe Kick | 下压踢 |
| Backflip | 后空翻 |
| Backstab | 背刺 |
| Ball Lightning | 球状闪电 |
| Bandage Up | 包扎 |
| Bane | 灾祸 |
| Barrage | 弹幕齐射 |
| Barricade | 壁垒 |
| Bash | 痛击 |
| Battle Hymn | 战歌 |
| Battle Trance | 战斗专注 |
| Beam Cell | 光束射线 |
| Become Almighty | 力大无穷 |
| Berserk | 狂暴 |
| Beta | 贝塔 |
| Biased Cognition | 偏差认知 |
| Bite | 噬咬 |
| Blade Dance | 刀刃之舞 |
| Blasphemy | 渎神 |
| Blaster | 爆破射线 |
| Blind | 致盲 |
| Blizzard | 暴雪 |
| Blood for Blood | 以血还血 |
| Bloodletting | 放血 |
| Bludgeon | 重锤 |
| Blur | 残影 |
| Body Slam | 全身撞击 |
| Boot Sequence | 启动流程 |
| Bouncing Flask | 弹跳药瓶 |
| Bowling Bash | 碰撞连击 |
| Brilliance | 光辉 |
| Brutality | 残暴 |
| Buffer | 缓冲 |
| Bullet Time | 子弹时间 |
| Bullseye | 瞄准靶心 |
| Burn | 灼伤 |
| Burning Pact | 燃烧契约 |
| Burst | 爆发 |
| Calculated Gamble | 计算下注 |
| Calm | 平静 |
| Caltrops | 铁蒺藜 |
| Capacitor | 扩容 |
| Carnage | 残杀 |
| Carve Reality | 改造现实 |
| Catalyst | 催化剂 |
| Causality | 因果始终 |
| Chaos | 混沌 |
| Charge Battery | 充电 |
| Chill | 冰寒 |
| Choke | 勒脖 |
| Chrysalis | 结茧 |
| Clarity | 明晰 |
| Clash | 交锋 |
| Claw | 爪击 |
| Cleanse Evil | 扫除邪恶 |
| Cleave | 顺劈斩 |
| Cloak and Dagger | 斗篷与匕首 |
| Clothesline | 金刚臂 |
| Clumsy | 笨拙 |
| Cold Snap | 寒流 |
| Collect | 收集 |
| Combust | 自燃 |
| Compile Driver | 编译冲击 |
| Concentrate | 全神贯注 |
| Conclude | 结末 |
| Conjure Blade | 聚能成刃 |
| Consecrate | 供奉 |
| Consume | 耗尽 |
| Coolheaded | 冷静头脑 |
| Core Surge | 核心电涌 |
| Corpse Explosion | 尸爆术 |
| Corruption | 腐化 |
| Creative AI | 创造性AI |
| Crescendo | 渐强 |
| Crippling Cloud | 致残毒云 |
| Crush Joints | 粉碎关节 |
| Curse of the Bell | 铃铛的诅咒 |
| Cut Through Fate | 斩破命运 |
| Dagger Spray | 匕首雨 |
| Dagger Throw | 投掷匕首 |
| Dark Embrace | 黑暗之拥 |
| Dark Shackles | 黑暗镣铐 |
| Darkness | 漆黑 |
| Dash | 冲刺 |
| Dazed | 晕眩 |
| Deadly Poison | 致命毒药 |
| Decay | 腐朽 |
| Deceive Reality | 欺瞒现实 |
| Deep Breath | 深呼吸 |
| Defend | 防御 |
| Defend | 防御 |
| Defend | 防御 |
| Defend | 防御 |
| Deflect | 偏折 |
| Defragment | 碎片整理 |
| Demon Form | 恶魔形态 |
| DEPRECATED | DEPRECATED |
| DEPRECATED | DEPRECATED |
| DEPRECATED | DEPRECATED |
| DEPRECATED Awakened Strike | DEPRECATED Awakened Strike |
| DEPRECATED Big Brain | DEPRECATED Big Brain |
| DEPRECATED Blessed | DEPRECATED Blessed |
| DEPRECATED Brilliance Aura | DEPRECATED Brilliance Aura |
| DEPRECATED Crescent Kick | DEPRECATED Crescent Kick |
| DEPRECATED Discipline | DEPRECATED 戒律 |
| DEPRECATED Experienced | DEPRECATED Experienced |
| DEPRECATED Flame Mastery | DEPRECATED Flame Mastery |
| DEPRECATED Flare | DEPRECATED Flare |
| DEPRECATED Flick | DEPRECATED 轻弹 |
| DEPRECATED Flicker | DEPRECATED Flicker |
| DEPRECATED Flow | DEPRECATED Flow |
| DEPRECATED Flow State | DEPRECATED 流转 |
| DEPRECATED Fury Aura | DEPRECATED Fury Aura |
| DEPRECATED Let Fate Decide | DEPRECATED Let Fate Decide |
| DEPRECATED Perfected Form | DEPRECATED Perfected Form |
| DEPRECATED Polymath | DEPRECATED Polymath |
| DEPRECATED Prediction | DEPRECATED Prediction |
| DEPRECATED Punishment | DEPRECATED Punishment |
| DEPRECATED Restraining Palm | DEPRECATED Restraining Palm |
| DEPRECATED Retreating Hand | DEPRECATED Retreating Hand |
| DEPRECATED Retribution | DEPRECATED Retribution |
| DEPRECATED Serenity | DEPRECATED 宁静 |
| DEPRECATED Shield | DEPRECATED Shield |
| DEPRECATED Soothing Aura | DEPRECATED Soothing Aura |
| DEPRECATED Step and Strike | 跨步打击 |
| DEPRECATED Sublime Slice | DEPRECATED Sublime Slice |
| DEPRECATED Survey | DEPRECATED Survey |
| DEPRECATED Swipe | DEPRECATED Swipe |
| DEPRECATED Thwack | DEPRECATED Thwack |
| DEPRECATED Torrent | DEPRECATED Torrent |
| DEPRECATED Ward Aura | DEPRECATED Ward Aura |
| DEPRECATED Windup | DEPRECATED Windup |
| Deus Ex Machina | 机械降神 |
| Deva Form | 天人形态 |
| Devotion | 虔信 |
| Die Die Die | 死吧死吧死吧 |
| Disarm | 缴械 |
| Discovery | 发现 |
| Distraction | 声东击西 |
| Dodge and Roll | 闪躲翻滚 |
| Doom and Gloom | 愁云惨淡 |
| Doppelganger | 双重存在 |
| Double Energy | 双倍能量 |
| Double Tap | 双发 |
| Doubt | 疑虑 |
| Dramatic Entrance | 闪亮登场 |
| Dropkick | 飞身踢 |
| Dual Wield | 双持 |
| Dualcast | 双重释放 |
| Echo Form | 回响形态 |
| Electrodynamics | 电动力学 |
| Empty Body | 化体为空 |
| Empty Fist | 化拳为空 |
| Empty Mind | 化智为空 |
| Endless Agony | 无尽苦痛 |
| Energy Pulse | 能量波动 |
| Enlightenment | 开悟 |
| Entrench | 巩固 |
| Envenom | 涂毒 |
| Equilibrium | 均衡 |
| Eruption | 暴怒 |
| Escape Plan | 逃脱计划 |
| Establishment | 确立基础 |
| Evaluate | 评估 |
| Eviscerate | 内脏切除 |
| Evolve | 进化 |
| Exhume | 发掘 |
| Expertise | 独门技术 |
| Expunger | 灭除之刃 |
| Fame and Fortune | 名利双收 |
| Fasting | 斋戒 |
| Fear No Evil | 不惧妖邪 |
| Feed | 狂宴 |
| Feel No Pain | 无惧疼痛 |
| Fiend Fire | 恶魔之焰 |
| Finesse | 妙计 |
| Finisher | 终结技 |
| Fire Breathing | 火焰吐息 |
| Fission | 裂变 |
| Flame Barrier | 火焰屏障 |
| Flash of Steel | 亮剑 |
| Flechettes | 飞镖 |
| Flex | 活动肌肉 |
| Flurry of Blows | 疾风连击 |
| Flux Capacitor | 通量电容器 |
| Flying Knee | 飞膝 |
| Flying Sleeves | 流云飞袖 |
| Follow-Up | 追击 |
| Footwork | 灵动步法 |
| Force Field | 力场 |
| Foreign Influence | 他山之石 |
| Foresight | 先见之明 |
| Forethought | 预谋 |
| FTL | 超越光速 |
| Fusion | 聚变 |
| Genetic Algorithm | 遗传算法 |
| Ghostly Armor | 幽灵铠甲 |
| Glacier | 冰川 |
| Glass Knife | 玻璃刀刃 |
| Go for the Eyes | 眼部攻击 |
| Good Instincts | 优秀直觉 |
| Grand Finale | 华丽收场 |
| Halt | 停顿 |
| Hand of Greed | 贪婪之手 |
| Havoc | 破灭 |
| Headbutt | 头槌 |
| Heatsinks | 散热片 |
| Heavy Blade | 重刃 |
| Heel Hook | 足跟勾 |
| Hello World | 你好，世界 |
| Hemokinesis | 御血术 |
| Hide | 躲藏 |
| Hologram | 全息影像 |
| Hyperbeam | 超能光束 |
| Immolate | 燔祭 |
| Impatience | 急躁 |
| Impervious | 岿然不动 |
| Indignation | 义愤填膺 |
| Infernal Blade | 地狱之刃 |
| Infinite Blades | 无限刀刃 |
| Inflame | 燃烧 |
| Injury | 受伤 |
| Inner Peace | 内心宁静 |
| Insight | 洞见 |
| Intimidate | 威吓 |
| Iron Wave | 铁斩波 |
| J.A.X. | J.A.X. |
| Jack of All Trades | 花样百出 |
| Judgment | 审判 |
| Juggernaut | 势不可当 |
| Just Lucky | 幸运一击 |
| Leap | 飞跃 |
| Leg Sweep | 扫腿 |
| Lesson Learned | 勤学精进 |
| Like Water | 如水 |
| Limit Break | 突破极限 |
| Live Forever | 永生不死 |
| Loop | 循环 |
| Machine Learning | 机器学习 |
| Madness | 疯狂 |
| Magnetism | 磁力 |
| Malaise | 萎靡 |
| Master of Strategy | 战略大师 |
| Master Reality | 操控现实 |
| Masterful Stab | 精巧刺击 |
| Mastery | 精通 |
| Mayhem | 乱战 |
| Meditate | 冥想 |
| Melter | 熔化 |
| Mental Fortress | 心灵堡垒 |
| Metallicize | 金属化 |
| Metamorphosis | 羽化 |
| Meteor Strike | 陨石打击 |
| Mind Blast | 心灵震慑 |
| Miracle | 奇迹 |
| Multi-Cast | 多重释放 |
| Necronomicurse | 死灵诅咒 |
| Neutralize | 中和 |
| Nightmare | 夜魇 |
| Nirvana | 涅槃 |
| Normality | 凡庸 |
| Noxious Fumes | 毒雾 |
| Offering | 祭品 |
| Omega | 欧米伽 |
| Omniscience | 通晓万物 |
| Outmaneuver | 抢占先机 |
| Overclock | 超频 |
| Pain | 疼痛 |
| Panacea | 万能药 |
| Panache | 神气制胜 |
| Panic Button | 应急按钮 |
| Parasite | 寄生 |
| Peace | 和睦 |
| Perfected Strike | 完美打击 |
| Perseverance | 坚韧 |
| Phantasmal Killer | 幻影杀手 |
| Piercing Wail | 尖啸 |
| Poisoned Stab | 带毒刺击 |
| Pommel Strike | 剑柄打击 |
| Power Through | 硬撑 |
| Pray | 祈祷 |
| Predator | 猎杀者 |
| Prepared | 早有准备 |
| Pressure Points | 点穴 |
| Pride | 傲慢 |
| Prostrate | 五体投地 |
| Protect | 护身 |
| Pummel | 连续拳 |
| Purity | 净化 |
| Quick Slash | 快斩 |
| Rage | 狂怒 |
| Ragnarok | 诸神之黄昏 |
| Rainbow | 彩虹 |
| Rampage | 暴走 |
| Reach Heaven | 立地升天 |
| Reaper | 死亡收割 |
| Reboot | 重启 |
| Rebound | 弹回 |
| Reckless Charge | 无谋冲锋 |
| Recursion | 递归 |
| Recycle | 回收 |
| Reflex | 本能反应 |
| Regret | 悔恨 |
| Reinforced Body | 硬化机体 |
| Reprogram | 重编程 |
| Riddle with Holes | 千穿百刺 |
| Rip and Tear | 狂乱撕扯 |
| Ritual Dagger | 仪式匕首 |
| Rupture | 撕裂 |
| Rushdown | 猛虎下山 |
| Sadistic Nature | 残虐天性 |
| Safety | 平安 |
| Sanctity | 圣洁 |
| Sands of Time | 时之沙 |
| Sash Whip | 腰带抽打 |
| Scrape | 刮削 |
| Scrawl | 潦草急就 |
| Searing Blow | 灼热攻击 |
| Second Wind | 重振精神 |
| Secret Technique | 秘密技法 |
| Secret Weapon | 秘密武器 |
| Seeing Red | 盛怒 |
| Seek | 搜寻 |
| Self Repair | 自我修复 |
| Sentinel | 哨卫 |
| Setup | 部署 |
| Sever Soul | 断魂斩 |
| Shame | 羞耻 |
| Shiv | 小刀 |
| Shockwave | 震荡波 |
| Shrug It Off | 耸肩无视 |
| Signature Move | 招牌技 |
| Simmering Fury | 怒火中烧 |
| Skewer | 串刺 |
| Skim | 快速检索 |
| Slice | 切割 |
| Slimed | 黏液 |
| Smite | 惩恶 |
| Sneaky Strike | 隐秘打击 |
| Spirit Shield | 精神护盾 |
| Spot Weakness | 观察弱点 |
| Stack | 堆栈 |
| Static Discharge | 静电释放 |
| Steam Barrier | 蒸汽护壁 |
| Storm | 雷暴 |
| Storm of Steel | 钢铁风暴 |
| Streamline | 精简改良 |
| Strike | 打击 |
| Strike | 打击 |
| Strike | 打击 |
| Strike | 打击 |
| Study | 研习 |
| Sucker Punch | 突然一拳 |
| Sunder | 分离 |
| Survivor | 生存者 |
| Sweeping Beam | 扫荡射线 |
| Swift Strike | 迅捷打击 |
| Swivel | 旋身 |
| Sword Boomerang | 飞剑回旋镖 |
| Tactician | 战术大师 |
| Talk to the Hand | 以手拒之 |
| Tantrum | 发泄 |
| Tempest | 暴风雨 |
| Terror | 恐怖 |
| The Bomb | 炸弹 |
| Thinking Ahead | 深谋远虑 |
| Third Eye | 天眼 |
| Through Violence | 以暴易暴 |
| Thunder Strike | 雷霆打击 |
| Thunderclap | 闪电霹雳 |
| Tools of the Trade | 必备工具 |
| Tranquility | 安宁 |
| Transcendence | 超凡脱俗 |
| Transmutation | 转化 |
| Trip | 绊倒 |
| True Grit | 坚毅 |
| Truth | 真知 |
| TURBO | 内核加速 |
| Twin Strike | 双重打击 |
| Unload | 乾坤一掷 |
| Unraveling | 彻悟 |
| Uppercut | 上勾拳 |
| Vault | 腾跃 |
| Vigilance | 警惕 |
| Violence | 暴力 |
| Void | 虚空 |
| Wallop | 当头棒喝 |
| Warcry | 战吼 |
| Wave of the Hand | 摆手 |
| Weave | 迂回 |
| Well-Laid Plans | 计划妥当 |
| Wheel Kick | 回环踢 |
| Whirlwind | 旋风斩 |
| White Noise | 白噪声 |
| Wild Strike | 狂野打击 |
| Windmill Strike | 旋转打击 |
| Wisdom | 睿智 |
| Wish | 许愿 |
| Worship | 敬拜 |
| Wound | 伤口 |
| Wraith Form | 幽魂形态 |
| Wrath | 愤怒 |
| Wreath of Flame | 火焰纹 |
| Writhe | 苦恼 |
| Zap | 电击 |
